"""Regression tests for the latent defects closed by TASK-20261001-06 (I5, I6,
I10) in msrnoise.flowing.

Each test pins the behavior stated by the card and the public docstrings,
derived independently of the implementation:

* I5: a neutron source must fit the state layout. It is a scalar, one value
  per group, one per cell (1-group only), or a (G, n) array; a one-element
  array acts as a scalar; a 1-D source of size G (G != n) is per group.
  When G == n >= 2 a 1-D source of that size reads both ways and raises
  ValueError asking for a (G, n) array (TASK-20261002-01 M6; it used to be
  taken per group). Anything else, in particular a 1-D length-n source with
  G > 1, raises ValueError asking for a (G, n) array (it used to fail with
  a bare numpy broadcast error).
* I6: a robin face has no default g. Every public entry that assembles the
  FV block (coupled_block, coupled_block_arrays, solve_coupled,
  solve_coupled_arrays) raises ValueError naming the face when a robin face
  has gamma None, as leakage() does (it used to default to g = 0, a
  reflecting face). Vacuum and reflecting faces need no gamma; vacuum is
  g = 1/0.7105 for every D (tested at D != 1).
* I10: in a uniform 1-group slab with reflecting faces and no delayed
  production lost (no families, zero-beta families only, or loop_time_s = 0
  with return fraction 1), the fundamental is the flat mode at
  sigma_a = nu_sigma_f: no leakage, and the steady balance of a flat flux
  is sigma_a*phi = (1-beta)*nu_sigma_f*phi + lambda*C with
  lambda*C = beta*nu_sigma_f*phi. critical_sigma_a used to return the next
  spatial mode, nu_sigma_f - D*(pi/L)**2, or a higher one on long slabs:
  when the top scan cell holds three roots (the flat root plus modes 1 and
  2), an endpoint det of the sign det takes above the root returned mode 2
  (REV-d8e23da-01). The nu_sigma_f*(1 -+ _CRIT_RTOL) window applies whenever
  det changes sign across it, whatever the scan found in the top grid cell.

Root tolerance. critical_sigma_a bisects to a relative bracket width
tol = 1e-13; near the flat root the det sign is roundoff-dominated over a
band measured at <= 4.4e-14 relative. _ROOT_RTOL = 1e-12 leaves a 10x
margin over tol and sits more than eight orders of magnitude below the
next spatial mode (D*(pi/L)**2/nu_sigma_f >= 3.9e-4 in every
configuration here, e.g. 9.9e-4 at D = 1, L = 1000 cm and 3.9e-4 at
D = 2.5, L = 2500 cm), so it cannot accept a wrong mode.

Comparison metrics use np.abs(ref).max() denominators (AGENTS.md).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from msrnoise import config, flowing, mesh

REPO_ROOT = Path(__file__).parents[1]
L = 100.
TAU = 8.
G_VAC = 1./0.7105

# 1-G and 2-G media (D != 1 so a D-dependent boundary rule is visible).
MED_1G = dict(D=2.5, v=2.2e5, sigma_a=.012, nu_sigma_f=.01, u=20.)
PRE_1G = [{'beta': .0065, 'lambda': .0784}]
# chi_prompt: the prompt fission spectrum, required for G >= 2
# (TASK-20261004-01).
MED_2G = dict(D=[1.5, 4.], v=[2.2e5, 1.1e4], sigma_a=[.0065, .024],
              nu_sigma_f=[.01, .01], u=20., scatter=[[0., .0005], [.004, 0.]],
              chi_prompt=[1., 0.])
PRE_2G = [{'beta': [.0065, .0065], 'chi': [.4, .6], 'lambda': .0784}]


def _arrays(G: int, n: int) -> dict:
    """Per-cell coefficients for the *_arrays entries: D varies per cell;
    2-G coefficients are explicit (G, n) arrays (unambiguous for any n)."""
    if G == 1:
        return dict(D=np.linspace(.8, 2.5, n), v=2.2e5, sigma_a=.012,
                    nu_sigma_f=.01, u=20., scatter=None, precursors=PRE_1G,
                    chi_prompt=None)

    def gn(vals):
        return np.repeat(np.asarray(vals, dtype=float)[:, None], n, axis=1)
    return dict(D=np.vstack([np.linspace(.8, 2.5, n), np.linspace(3., 4.5, n)]),
                v=gn(MED_2G['v']), sigma_a=gn(MED_2G['sigma_a']),
                nu_sigma_f=gn(MED_2G['nu_sigma_f']), u=20.,
                scatter=MED_2G['scatter'], precursors=PRE_2G,
                chi_prompt=MED_2G['chi_prompt'])


def _entry(name: str, G: int, n: int, omega: float = .5, source_n=1., **faces):
    """Call one public FV entry on a 1-G or 2-G problem (8 s loop, r = 1)."""
    m = mesh.slab_1d(L, n)
    med, pre = (MED_1G, PRE_1G) if G == 1 else (MED_2G, PRE_2G)
    if name == 'coupled_block':
        return flowing.coupled_block(m, med, pre, omega, TAU, 1., **faces)
    if name == 'solve_coupled':
        return flowing.solve_coupled(m, med, pre, omega, TAU, 1.,
                                     source_n=source_n, **faces)
    a = _arrays(G, n)
    args = (m, a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'], a['u'],
            a['precursors'], omega, TAU, 1., a['scatter'])
    if name == 'coupled_block_arrays':
        return flowing.coupled_block_arrays(*args, chi_prompt=a['chi_prompt'], **faces)
    if name == 'solve_coupled_arrays':
        return flowing.solve_coupled_arrays(*args, source_n=source_n,
                                            chi_prompt=a['chi_prompt'], **faces)
    raise AssertionError(name)


def _phi(x) -> np.ndarray:
    """Stacked (G, n) flux of a solve_coupled* result."""
    return np.atleast_2d(np.asarray(x[0]))


# --------------------------------------------------------------------------
# I5: neutron source shapes (flowing._fill_source_n via solve_coupled*)
# --------------------------------------------------------------------------

_N5 = 40


@pytest.mark.parametrize('entry', ['solve_coupled', 'solve_coupled_arrays'])
@pytest.mark.parametrize('G,source', [
    (2, np.linspace(1., 2., _N5)),          # 1-D length n, G > 1: the documented case
    (2, np.ones(3)),                        # neither scalar, per group, nor (G, n)
    (2, np.ones((2, _N5-1))),               # wrong cell count
    (1, np.ones(3)),                        # 1-G, wrong cell count
], ids=['2g-flat-n', '2g-size3', '2g-G-by-n-1', '1g-size3'])
def test_i5_ill_shaped_source_asks_for_g_by_n(entry, G, source):
    with pytest.raises(ValueError, match=r'pass \(G, n\)'):
        _entry(entry, G, _N5, source_n=source)


@pytest.mark.parametrize('entry', ['solve_coupled', 'solve_coupled_arrays'])
def test_i5_one_element_source_is_a_scalar(entry):
    # Non-regression: identical right-hand sides give bitwise identical solves.
    for G in (1, 2):
        ref = _phi(_entry(entry, G, _N5, source_n=1.5))
        for one in (np.array([1.5]), [1.5], np.array([[1.5]])):
            np.testing.assert_array_equal(_phi(_entry(entry, G, _N5, source_n=one)), ref)


@pytest.mark.parametrize('entry', ['solve_coupled', 'solve_coupled_arrays'])
def test_i5_documented_layouts_unchanged(entry):
    # Non-regression of the documented layouts: scalar, per group, per cell
    # (1-group), and (G, n) group-major.
    n = _N5
    q = np.linspace(.5, 1.5, n)
    # 1-G: per-cell 1-D length n == (1, n); a constant per-cell == scalar.
    p1 = _phi(_entry(entry, 1, n, source_n=q))
    np.testing.assert_array_equal(_phi(_entry(entry, 1, n, source_n=q[None, :])), p1)
    np.testing.assert_array_equal(_phi(_entry(entry, 1, n, source_n=np.full(n, 2.))),
                                  _phi(_entry(entry, 1, n, source_n=2.)))
    # 2-G: scalar == per group (equal values) == full (G, n).
    s = _phi(_entry(entry, 2, n, source_n=1.5))
    for alt in ([1.5, 1.5], np.full((2, n), 1.5)):
        np.testing.assert_array_equal(_phi(_entry(entry, 2, n, source_n=alt)), s)
    # Per group [a, b] == the (G, n) array holding a in group 0, b in group 1.
    pg = _phi(_entry(entry, 2, n, source_n=[1., .25]))
    gn = np.vstack([np.full(n, 1.), np.full(n, .25)])
    np.testing.assert_array_equal(_phi(_entry(entry, 2, n, source_n=gn)), pg)
    # (G, n) is group-major: row g is group g's per-cell source. Check
    # against a right-hand side assembled by hand on the same block.
    src = np.vstack([q, 2.-q])
    got = _phi(_entry(entry, 2, n, source_n=src))
    blk = _entry('coupled_block' if entry == 'solve_coupled' else 'coupled_block_arrays',
                 2, n)
    b = np.zeros(blk.shape[0], dtype=complex)
    b[:n], b[n:2*n] = q, 2.-q
    x = spsolve(blk, b)
    want = np.vstack([x[:n], x[n:2*n]])
    assert np.abs(got-want).max()/np.abs(want).max() < 1e-13


@pytest.mark.parametrize('entry', ['solve_coupled', 'solve_coupled_arrays'])
def test_i5_size_g_source_ambiguous_when_g_equals_n(entry):
    # With G == n cells a 1-D size-G source is one value per group or one
    # per cell (TASK-20261002-01 M6): it raises ValueError asking for an
    # explicit (G, n) array. Both explicit layouts are accepted and differ.
    # coupled_block passes the medium's group count, so solve_coupled poses
    # G == n too (a 2-G medium on 2 cells used to fail its scatter check).
    n = 2
    a, c = 1., .25
    with pytest.raises(ValueError, match=r'ambiguous.*\(G, n\)'):
        _entry(entry, 2, n, source_n=[a, c])
    per_group = _phi(_entry(entry, 2, n, source_n=[[a, a], [c, c]]))
    per_cell = _phi(_entry(entry, 2, n, source_n=[[a, c], [a, c]]))
    assert np.all(np.isfinite(per_group)) and np.all(np.isfinite(per_cell))
    assert np.abs(per_group-per_cell).max() > 1e-3*np.abs(per_cell).max()
    # A scalar is unambiguous: the same as the uniform (G, n) array.
    np.testing.assert_array_equal(_phi(_entry(entry, 2, n, source_n=a)),
                                  _phi(_entry(entry, 2, n, source_n=[[a, a], [a, a]])))


# --------------------------------------------------------------------------
# I6: a robin face requires gamma at solver level
# --------------------------------------------------------------------------

_ENTRIES = ['coupled_block', 'coupled_block_arrays', 'solve_coupled',
            'solve_coupled_arrays']
_N6 = 20


@pytest.mark.parametrize('entry', _ENTRIES)
@pytest.mark.parametrize('G', [1, 2])
@pytest.mark.parametrize('faces,named', [
    (dict(left='robin'), 'gamma_left'),
    (dict(right='robin'), 'gamma_right'),
    (dict(left='robin', right='vacuum'), 'gamma_left'),
    (dict(left='vacuum', right='robin'), 'gamma_right'),
    (dict(left='robin', right='robin', gamma_left=.3), 'gamma_right'),
    (dict(left='robin', right='robin', gamma_right=.3), 'gamma_left'),
    (dict(left='robin', right='robin', gamma_left=None, gamma_right=.3), 'gamma_left'),
    (dict(left='reflecting', right='robin', gamma_left=.3, gamma_right=None),
     'gamma_right'),
], ids=['robin-refl', 'refl-robin', 'robin-vac', 'vac-robin', 'robin-robin-gl',
        'robin-robin-gr', 'explicit-None-left', 'explicit-None-right'])
def test_i6_robin_face_without_gamma_raises_naming_the_face(entry, G, faces, named):
    with pytest.raises(ValueError, match=rf'{named}.*robin'):
        _entry(entry, G, _N6, **faces)


def _boundary_shift(entry: str, G: int, **faces) -> np.ndarray:
    """Block minus the all-reflecting block (dense)."""
    n = _N6
    return (_entry(entry, G, n, **faces).toarray()
            - _entry(entry, G, n).toarray())


def _expected_shift(G: int, C: int, gl, gr) -> np.ndarray:
    """A face with coefficient g adds +g/dx to its boundary cell's neutron
    diagonal (the block is coef*I - L and the face removes g*phi/dx)."""
    n = _N6
    dx = mesh.slab_1d(L, n).cell_widths
    out = np.zeros((n*(G+C), n*(G+C)))
    for g in range(G):
        out[g*n, g*n] += gl[g]/dx[0]
        out[g*n+n-1, g*n+n-1] += gr[g]/dx[-1]
    return out


@pytest.mark.parametrize('entry', ['coupled_block', 'coupled_block_arrays'])
@pytest.mark.parametrize('G', [1, 2])
def test_i6_vacuum_and_reflecting_faces_need_no_gamma(entry, G):
    # Non-regression: vacuum is g = 1/0.7105 for every D (D != 1 and varying
    # per cell here); reflecting adds nothing; gamma is ignored on both.
    zero, vac = [0.]*G, [G_VAC]*G
    for left, right, gl, gr in (('vacuum', 'vacuum', vac, vac),
                                ('vacuum', 'reflecting', vac, zero),
                                ('reflecting', 'vacuum', zero, vac)):
        shift = _boundary_shift(entry, G, left=left, right=right)
        want = _expected_shift(G, 1, gl, gr)
        np.testing.assert_allclose(shift, want, rtol=0, atol=1e-12*np.abs(want).max())
        ignored = _boundary_shift(entry, G, left=left, right=right,
                                  gamma_left=.3, gamma_right=.7)
        np.testing.assert_array_equal(ignored, shift)
    assert not np.any(_boundary_shift(entry, G, left='reflecting', right='reflecting',
                                      gamma_left=None, gamma_right=None))


@pytest.mark.parametrize('entry', ['coupled_block', 'coupled_block_arrays'])
@pytest.mark.parametrize('G', [1, 2])
def test_i6_explicit_robin_gamma_unchanged(entry, G):
    # Non-regression: an explicit robin g (scalar or per group) is used as given.
    for gl, gr in ((.5, .25), ([.3, .7][:G], [.9, .1][:G])):
        shift = _boundary_shift(entry, G, left='robin', right='robin',
                                gamma_left=gl, gamma_right=gr)
        gla = np.broadcast_to(np.atleast_1d(gl), (G,))
        gra = np.broadcast_to(np.atleast_1d(gr), (G,))
        want = _expected_shift(G, 1, gla, gra)
        np.testing.assert_allclose(shift, want, rtol=0, atol=1e-12*np.abs(want).max())
    # robin with g = 0 is the reflecting face.
    assert not np.any(_boundary_shift(entry, G, left='robin', right='robin',
                                      gamma_left=0., gamma_right=0.))


@pytest.mark.parametrize('entry', ['solve_coupled', 'solve_coupled_arrays'])
def test_i6_explicit_robin_solve_matches_block_solve(entry):
    # Non-regression at solver level: the explicit-gamma robin solve is the
    # direct solve of the explicit-gamma robin block.
    n = _N6
    faces = dict(left='robin', right='robin', gamma_left=.5, gamma_right=.25)
    blk = _entry('coupled_block' if entry == 'solve_coupled' else 'coupled_block_arrays',
                 1, n, **faces)
    b = np.zeros(blk.shape[0], dtype=complex)
    b[:n] = 1.
    want = spsolve(blk, b)[:n]
    got = np.asarray(_entry(entry, 1, n, **faces)[0])
    assert np.abs(got-want).max()/np.abs(want).max() < 1e-13


# --------------------------------------------------------------------------
# I10: 1-G critical_sigma_a finds the flat fundamental at nu_sigma_f
# --------------------------------------------------------------------------

NU = .01
_ROOT_RTOL = 1e-12
ZERO1 = [{'beta': 0.0, 'lambda': .0784}]
ZERO2 = [{'beta': 0.0, 'lambda': .0784}, {'beta': 0.0, 'lambda': 1.2}]
PRE1 = [{'beta': .0065, 'lambda': .0784}]
SIX = [dict(beta=b, **{'lambda': l}) for b, l in zip(
    [.000215, .001424, .001274, .002568, .000748, .000273],
    [.0124, .0305, .111, .301, 1.14, 3.01])]


def _med(sigma_a: float, D: float = 1.) -> dict:
    return dict(D=D, v=2.2e5, sigma_a=sigma_a, nu_sigma_f=NU, u=20.)


# (precursors, length, loop_time_s, return_fraction, medium sigma_a). The
# medium sigma_a only sets the scan's starting scale; the endpoint det is
# then exactly zero or a roundoff of either sign, which selects the bracket
# (on the reference platform sigma_a = nu_sigma_f took the endpoint bracket
# [nu, nu*(1+1e-5)] and 0.00815 at L = 1000 cm the [nu*(1-+1e-5)] one; the
# forced-sign test below pins each bracket independently of roundoff).
NO_LOSS = [
    ([], 100., None, 1., .01),
    ([], 1000., 8., 1., .01),
    ([], 1000., None, 1., .00815),
    (ZERO1, 100., None, 1., .0084),
    (ZERO2, 1000., 8., .9, .00815),
    (PRE1, 1000., 0., 1., .01),
    (PRE1, 1000., 0., 1., .0084),
    (SIX, 100., 0., 1., .0084),
]
NO_LOSS_IDS = ['none-L100-open', 'none-L1000-loop8', 'none-L1000-open-sa.00815',
               'zero-L100-open', 'zero2-L1000-loop8r.9', 'tau0-L1000',
               'tau0-L1000-sa.0084', 'six-tau0-L100']


@pytest.mark.parametrize('pre,length,tau,r,sa0', NO_LOSS, ids=NO_LOSS_IDS)
def test_i10_flat_fundamental_at_nu_sigma_f(pre, length, tau, r, sa0):
    root = flowing.critical_sigma_a(_med(sa0), pre, length, tau, r)
    assert isinstance(root, float)
    assert abs(root-NU) <= _ROOT_RTOL*NU, (root-NU)/NU


@pytest.mark.parametrize('pre,length,tau,r,sa0', [NO_LOSS[i] for i in (1, 4, 5, 7)],
                         ids=[NO_LOSS_IDS[i] for i in (1, 4, 5, 7)])
def test_i10_static_reference_is_positive_and_flat(pre, length, tau, r, sa0):
    m = mesh.slab_1d(length, 32)
    st = flowing.static_reference_cell_averages(_med(sa0), pre, length, tau, r, m)
    assert abs(st['sigma_a']-NU) <= _ROOT_RTOL*NU
    phi = np.asarray(st['phi0'])
    assert np.abs(np.imag(phi)).max() <= 1e-12*np.abs(phi).max()
    phi = np.real(phi)
    assert phi.min() > 0
    # Flat, with the unit-production normalization sum nu*phi*dx = 1.
    flat = 1./(NU*length)
    assert np.abs(phi-flat).max()/flat < 1e-9      # measured <= 8.5e-11
    for p, c in zip(pre, st['C0']):
        c = np.real(np.asarray(c))
        if p['beta'] == 0:
            # A zero-beta family holds no population (relative to the
            # population a beta = 1 family would hold at this flux).
            assert np.abs(c).max() <= 1e-12*NU*flat/p['lambda']
        else:
            # Precursor equilibrium of the flat flux: lambda*C = beta*nu*phi.
            ceq = p['beta']*NU*flat/p['lambda']
            assert np.abs(c-ceq).max()/ceq < 1e-8   # measured <= 7.4e-10


def _force_endpoint_det(monkeypatch, med: dict, mode: str | None) -> tuple[list, float]:
    """Replace the steady system at the scan endpoint sigma_a = nu_sigma_f by
    an exactly singular one ('zero'), or by the system a relative 1e-9 below
    ('below') or above ('above') the flat root: the three ways the endpoint
    det can come out (exact zero, roundoff of either sign). mode None only
    records. Returns the list of evaluated scales and the endpoint scale."""
    nu, sa0 = float(med['nu_sigma_f']), float(med['sigma_a'])
    end = nu/sa0
    orig = flowing._steady_system
    calls: list[float] = []

    def spy(*args):
        scale = args[-1]
        calls.append(float(scale))
        if mode is not None and scale == end:
            if mode == 'zero':
                m, mv = orig(*args)
                m = np.array(m, copy=True)
                m[0] = 0.
                return m, mv
            return orig(*args[:-1], end*(1.+(1e-9 if mode == 'above' else -1e-9)))
        return orig(*args)

    monkeypatch.setattr(flowing, '_steady_system', spy)
    return calls, end


def _bisected_bracket(calls: list, end: float, low: float) -> str:
    """The bracket critical_sigma_a bisected, read from the scales it
    evaluated (end = nu/sa0, low = nu*(1 - _CRIT_RTOL)/sa0). Bisection
    starts by evaluating its lower end, so the window nu*(1 -+ _CRIT_RTOL)
    evaluates low twice (the sign test across the window, then the
    bisection) and the endpoint bracket [nu, nu*(1 + _CRIT_RTOL)] evaluates
    end twice (the scan, then the bisection). The scan bracket evaluates end
    once (the scan) and low at most once (the sign test, whether or not it
    is made). Only which interval was bisected is read, not whether the
    window's sign test was made."""
    n_low, n_end = calls.count(low), calls.count(end)
    assert n_end >= 1          # the scan always evaluates its endpoint
    if n_low >= 2:
        return 'window'
    if n_end >= 2:
        return 'endpoint'
    return 'scan'


def _det_fn(med: dict, pre: list, length: float, tau, r: float):
    """det of the steady boundary system as a function of f, sigma_a =
    nu_sigma_f*f, from the module functions as they are now (call it before
    monkeypatching)."""
    sa0 = float(med['sigma_a'])
    reg = flowing._region_tables(None, length, 1, med)
    arrs = flowing._precursor_arrays(pre, 1)
    steady = flowing._steady_system

    def det(f: float) -> float:
        m, _ = steady(reg, pre, *arrs, 1, tau, r, NU*f/sa0)
        return float(np.linalg.det(m).real)
    return det


@pytest.mark.parametrize('mode,pre,length,tau,r,bracket', [
    ('zero', [], 100., None, 1., 'endpoint'),
    ('zero', [], 1000., None, 1., 'endpoint'),
    ('zero', PRE1, 1000., 0., 1., 'endpoint'),
    ('below', [], 100., None, 1., 'endpoint'),
    ('below', ZERO1, 1000., 8., .9, 'endpoint'),
    ('below', PRE1, 1000., 0., 1., 'endpoint'),
    ('above', [], 1000., None, 1., 'window'),
    ('above', ZERO2, 1000., 8., .9, 'window'),
    # Control (root right at b4144af and since): above the root, a short
    # slab's top grid cell holds only the flat root, which the scan brackets
    # too. The window applies whenever det changes sign across it, whatever
    # the scan found in the top grid cell, so the window is bisected (db17884
    # bisected the scan's bracket, to the same root).
    ('above', [], 100., None, 1., 'window'),
], ids=['zero-L100', 'zero-L1000', 'zero-tau0-L1000', 'below-L100',
        'below-zero-L1000', 'below-tau0-L1000', 'above-L1000', 'above-zero2-L1000',
        'control-above-L100'])
def test_i10_endpoint_brackets(monkeypatch, mode, pre, length, tau, r, bracket):
    """Both brackets of the endpoint rule, independent of the platform's
    roundoff: 'endpoint' is [nu, nu*(1 + _CRIT_RTOL)] (endpoint det zero or
    of the sign below the root); 'window' is nu*(1 -+ _CRIT_RTOL) (endpoint
    det of the sign above the root: on a long slab the next mode shares the
    top grid cell, so the scan sees no sign change there; on a short one the
    scan brackets the flat root itself, and the window applies all the
    same)."""
    med = _med(.0084, D=2.5)
    rt = flowing._CRIT_RTOL
    nu, sa0 = NU, .0084
    if mode != 'zero':
        # The construction's premise: the flat root lies between the
        # replaced endpoint ('below') and nu*(1 + _CRIT_RTOL), or not
        # ('above').
        det = _det_fn(med, pre, length, tau, r)
        d_up = det(1.+rt)
        assert det(1.-1e-9)*d_up < 0 < det(1.+1e-9)*d_up
    calls, end = _force_endpoint_det(monkeypatch, med, mode)
    root = flowing.critical_sigma_a(med, pre, length, tau, r)
    assert abs(root-nu) <= _ROOT_RTOL*nu, (root-nu)/nu
    assert _bisected_bracket(calls, end, nu*(1.-rt)/sa0) == bracket


# The top scan cell: critical_sigma_a scans det on np.linspace(0.4*nu, nu,
# 201) (0.3 % of nu per cell) downward from nu, so its top cell is
# [_SCAN_TOP*nu, nu].
_SCAN_TOP = float(np.linspace(.4*NU, NU, 201)[-2]/NU)
TINY = [{'beta': 4e-5, 'lambda': .0784}]


def _top_cell_roots(det) -> int:
    """Roots of det in [_SCAN_TOP*nu, nu*(1 + 1e-9)], as sign changes on a
    1e-5-spaced sampling of [_SCAN_TOP, 1 - 1e-9] (the spatial modes in the
    cell are >= 3.9e-4 apart and from nu here) plus one more point,
    1 + 1e-9, which must carry the flat root (asserted)."""
    f = np.append(np.linspace(_SCAN_TOP, 1.-1e-9, 301), 1.+1e-9)
    d = np.array([det(x) for x in f])
    assert d[-2]*d[-1] < 0            # the flat root at nu
    return int(np.sum(d[:-1]*d[1:] < 0))


# No delayed production lost and a long slab: the top scan cell holds three
# roots, the flat root and spatial modes 1 and 2 (nu - D*(2*pi/L)**2 above
# _SCAN_TOP*nu, mode 3 below it; with a family returned at tau = 0 the modes
# shift a little). (precursors, length, loop_time_s, return_fraction, D)
THREE_ROOTS_FORCED = [
    ([], 1500., None, 1., 1.),
    ([], 2500., None, 1., 2.5),
    (ZERO2, 1500., 8., .9, 1.),
    (TINY, 800., 0., 1., .3),
]


@pytest.mark.parametrize('pre,length,tau,r,D', THREE_ROOTS_FORCED,
                         ids=['none-D1-L1500-open', 'none-D2.5-L2500-open',
                              'zero2-D1-L1500-loop8r.9', 'tiny-D.3-L800-tau0'])
def test_i10_three_roots_in_top_cell_forced_above(monkeypatch, pre, length, tau, r, D):
    """REV-db17884-01, independent of the platform's roundoff: the top scan
    cell holds three roots and the endpoint det is forced to the sign det
    takes above the flat root, so the scan sees a sign change (an odd root
    count) in that cell, and bisecting it returns mode 2 (relative -1.75e-3
    at D = 1, L = 1500 cm on db17884). The window brackets the flat root."""
    sa0 = .0084
    med = _med(sa0, D=D)
    rt = flowing._CRIT_RTOL
    det = _det_fn(med, pre, length, tau, r)
    assert _top_cell_roots(det) == 3
    d_up = det(1.+rt)
    assert det(1.-1e-9)*d_up < 0 < det(1.+1e-9)*d_up
    assert det(_SCAN_TOP)*det(1.+1e-9) < 0    # the scan sees the odd count
    calls, end = _force_endpoint_det(monkeypatch, med, 'above')
    root = flowing.critical_sigma_a(med, pre, length, tau, r)
    assert abs(root-NU) <= _ROOT_RTOL*NU, (root-NU)/NU
    assert _bisected_bracket(calls, end, NU*(1.-rt)/sa0) == 'window'


# The same three-root cells with the endpoint det left to roundoff. On the
# reference platform each endpoint det has the sign det takes above the
# root and db17884 returned mode 2 (relative -1.58e-3, -1.75e-3, -1.75e-3,
# -1.88e-3); that sign is platform roundoff, so only the three-root premise,
# the root and the references' acceptance of it are asserted.
# (precursors, length, loop_time_s, return_fraction, D, medium sigma_a)
THREE_ROOTS_NATURAL = [
    ([], 2500., None, 1., 2.5, .00815),
    ([], 1500., 8., 1., 1., .00815),
    (ZERO2, 1500., 8., .9, 1., .00815),
    (TINY, 800., 0., 1., .3, .01),
]


@pytest.mark.parametrize('pre,length,tau,r,D,sa0', THREE_ROOTS_NATURAL,
                         ids=['none-D2.5-L2500-open-sa.00815', 'none-D1-L1500-loop8-sa.00815',
                              'zero2-D1-L1500-loop8r.9-sa.00815', 'tiny-D.3-L800-tau0-sa.01'])
def test_i10_three_roots_in_top_cell_natural_roundoff(pre, length, tau, r, D, sa0):
    med = _med(sa0, D=D)
    assert _top_cell_roots(_det_fn(med, pre, length, tau, r)) == 3
    root = flowing.critical_sigma_a(med, pre, length, tau, r)
    assert abs(root-NU) <= _ROOT_RTOL*NU, (root-NU)/NU
    # The static reference accepts it (on the mode-2 root it raised "not a
    # positive fundamental mode"): positive and flat.
    st = flowing.static_reference_cell_averages(med, pre, length, tau, r,
                                                mesh.slab_1d(length, 32))
    assert abs(st['sigma_a']-NU) <= _ROOT_RTOL*NU
    phi = np.asarray(st['phi0'])
    assert np.abs(np.imag(phi)).max() <= 1e-12*np.abs(phi).max()
    phi = np.real(phi)
    assert phi.min() > 0
    flat = 1./(NU*length)
    assert np.abs(phi-flat).max()/flat < 1e-9      # measured <= 2.1e-10


def _first_order_loss(beta: float, lam: float, length: float, tau, r: float,
                      u: float = 20.) -> float:
    """First-order (flat-flux) relative sigma_a offset of a uniform 1-G slab
    that loses delayed production through the loop. With a = lam*L/u and
    H = r*exp(-lam*tau) (H = 0 for an open inlet), the flat-flux precursor
    profile has C(L) = C_eq*(1 - e^-a)/(1 - H*e^-a), C_eq = beta*nu*phi/lam,
    and the integrated balance gives sigma_a/nu - 1 =
    -(beta/a)*(1 - H)*(1 - e^-a)/(1 - H*e^-a)."""
    a = lam*length/u
    H = 0. if tau is None else r*np.exp(-lam*tau)
    return float(-(beta/a)*(1.-H)*(1.-np.exp(-a))/(1.-H*np.exp(-a)))


@pytest.mark.parametrize('length', [600., 1000.])
def test_i10_tiny_delayed_loss_within_window_is_found(length):
    # A fundamental within _CRIT_RTOL below nu_sigma_f that shares the top
    # grid cell with the next mode (long slab, open inlet, tiny beta) is
    # missed by the scan; the window bracket finds it. The second-order
    # term is ~offset/gap relative (gap = D*(pi/L)**2/nu ~ 1e-3), measured
    # <= 1.9e-4; 1e-3 bounds it.
    pre = [{'beta': 1e-6, 'lambda': .0784}]
    root = flowing.critical_sigma_a(_med(.01), pre, length, None, 1.)
    rel = (root-NU)/NU
    want = _first_order_loss(1e-6, .0784, length, None, 1.)
    assert -flowing._CRIT_RTOL < want < 0
    assert abs(rel-want) <= 1e-3*abs(want), (rel, want)
    st = flowing.static_reference_cell_averages(_med(.01), pre, length, None, 1.,
                                                mesh.slab_1d(length, 32))
    assert np.real(np.asarray(st['phi0'])).min() > 0


# b4144af roots of 1-G cases WITH delayed loss (positive fundamentals: the
# static reference accepts each). They do not depend on the endpoint rule.
_SHIPPED = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_1g_flowing.yaml')
LOSSY = [
    (_med(.01), PRE1, 100., None, 1., 0.009946190021921795),
    (_med(.01), PRE1, 1000., 8., 1., 0.009991318308380868),
    (_med(.01), PRE1, 1000., 0., .9, 0.009998306906496435),
    (_med(.01), SIX, 100., 8., 1., 0.009968523620368942),
    (_SHIPPED['medium'], _SHIPPED['precursors'], 100., 8., 1., 0.009961383758325103),
]


@pytest.mark.parametrize('med,pre,length,tau,r,root_b4144af', LOSSY,
                         ids=['pre-L100-open', 'pre-L1000-loop8', 'pre-L1000-tau0-r.9',
                              'six-L100-loop8', 'shipped-L100-loop8'])
def test_i10_delayed_loss_root_unchanged(med, pre, length, tau, r, root_b4144af):
    root = flowing.critical_sigma_a(med, pre, length, tau, r)
    assert abs(root-root_b4144af) <= _ROOT_RTOL*root_b4144af
    # Below nu_sigma_f by the lost delayed production, far outside the
    # endpoint window.
    assert (NU-root)/NU > 10*flowing._CRIT_RTOL


@pytest.mark.parametrize('case,in_top_cell', [(2, True), (0, False)],
                         ids=['pre-L1000-tau0-r.9-top-cell', 'pre-L100-open'])
def test_i10_scan_bracket_kept_below_window(monkeypatch, case, in_top_cell):
    # Control for the window applied whatever the scan found in the top grid
    # cell: a fundamental below the window (delayed loss) leaves no sign
    # change across it, so the scan's own bracket is bisected and the root is
    # unchanged, also when that fundamental lies in the top grid cell (the
    # case the window's old guard used to skip).
    med, pre, length, tau, r, root_b4144af = LOSSY[case]
    rt = flowing._CRIT_RTOL
    det = _det_fn(med, pre, length, tau, r)
    assert det(1.-rt)*det(1.+rt) > 0
    assert (det(_SCAN_TOP)*det(1.) < 0) == in_top_cell
    calls, end = _force_endpoint_det(monkeypatch, med, None)
    root = flowing.critical_sigma_a(med, pre, length, tau, r)
    assert abs(root-root_b4144af) <= _ROOT_RTOL*root_b4144af
    sa0 = float(med['sigma_a'])
    assert _bisected_bracket(calls, end, NU*(1.-rt)/sa0) == 'scan'


@pytest.mark.parametrize('length,eps', [(1000., 1e-4), (100., 1e-2)])
def test_i10_small_delayed_loss_matches_first_order(length, eps):
    # Non-regression with an analytic anchor: tau = 0, r = 1 - eps loses a
    # fraction eps of the returning precursors; the root follows the
    # flat-flux first-order formula. The second-order (flux-shape) term is
    # ~offset/gap relative, measured 2.2e-5 (L = 1000 cm, offset 1.7e-7,
    # inside the endpoint window) and 1.9e-5 (L = 100 cm, offset 1.6e-4).
    root = flowing.critical_sigma_a(_med(.01), PRE1, length, 0., 1.-eps)
    rel = (root-NU)/NU
    want = _first_order_loss(.0065, .0784, length, 0., 1.-eps)
    assert abs(rel-want) <= 1e-3*abs(want), (rel, want)
