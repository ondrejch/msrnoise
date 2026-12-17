"""TASK-20261011-01 H1 (backlog hygiene, the numerics modules; fix a43e49f):
tests of B57, B93, B118, B49 and B119, written by the H1 test author from
the card's preregistered behaviour and the committed code.

* B57: flowing.neutron_block, the 1-group FV neutron block, builds and
  equals (i omega/v + sigma_a - (1 - beta_T) nu_sigma_f) I - leakage(mesh,
  D) with reflecting faces (card T-B57), against an explicit tridiagonal
  written here from the FV formula (D != 1, graded cells) and against the
  neutron rows of flowing.coupled_block; G = 2 still raises. At 720b960 it
  raised TypeError (a complex scalar to scipy.sparse.diags).
* B93: critical_sigma_a (hence critical_nu_sigma_f),
  static_reference_cell_averages and harmonic_reference_cell_averages run
  operators.check_precursors at entry, on both steady paths and with a
  supplied sigma_a: invalid precursor data raises its message (T-B93: (a)
  lambda = -0.08 at an open inlet, the TASK-20261007-04 r1 example that
  returned the certified root 0.005999535807125942 at 720b960; (b) beta =
  -1e-3; (c) sum beta = 1.0 in one group; plus a bad second family, a NaN
  beta, lambda = 0 with a loop, and a family with beta = 0 in every group
  and lambda <= 0, alone or second, REV-5fc8c72-01). Valid data is
  unchanged bit for bit (the same calls with the check made a no-op).
* B118: msrnoise.uinf refuses a missing medium or precursor key as a
  ValueError 'uinf.<function>: ...' naming the key, for each of its five
  public functions (T-B118); a missing face is Python's TypeError; a
  KeyError raised elsewhere is not converted.
* B49: the dominance refusal says two roots closer than the final cell
  "can show none" and keeps the substring pinned by test_scan_dominance.
* B119 (REV-631c5ca-01, the P4c-U verifier's surviving uinf mutants):
  VM16 (factor grid capped at 2) and VM12 (self-scatter counted as
  out-scatter) against closed forms of the u = infinity reflecting slab
  (flat fundamental: sigma_a = s nu_sigma_f (1 - beta + beta L/T) in one
  group, the 2 x 2 eigenproblem in two); VM17 (propagating layout at the
  steady rate) against a closed form of the 1-group propagating response
  at 1e7 rad/s; VM4b, VM10, VM10b and VM26 (the estimates' component and
  row sets) by a spy on msrnoise.uinf's own _component_discrepancy /
  _shape_discrepancy (the tests/test_uinf.py U6 precedent): every returned
  component, cell set and point set is compared by the estimate.

Closed forms and explicit operators are derived here from the documented
equations (module docstrings of msrnoise.uinf and flowing.leakage), with
no msrnoise solver code reused. Metrics use abs-max denominators; the
measured values quoted are owl's SkylakeX and OPENBLAS_CORETYPE=Haswell
kernels at a43e49f. Nothing here needs 00runs/ data; the module runs in
about 12 s on owl (4 OpenBLAS threads).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from msrnoise import flowing, uinf
from msrnoise.mesh import Mesh1D, slab_1d

POS = 'finite nonnegative beta and positive lambda required'
SUM = 'sum of precursor beta over families must be less than one in every group'
REFL = dict(left='reflecting', right='reflecting')


def _rel(a, t) -> float:
    """max|a - t| / max|t| (abs-max denominator)."""
    a, t = np.asarray(a), np.asarray(t)
    return float(np.abs(a-t).max()/np.abs(t).max())


# ==========================================================================
# B57: flowing.neutron_block
# ==========================================================================

B57_MED = dict(D=1.3, v=2.2e5, sigma_a=0.01, nu_sigma_f=0.0102, u=20.)
B57_ONE = [{'beta': 0.0064, 'lambda': 0.0784}]
B57_TWO = [{'beta': 0.0021, 'lambda': 0.0124}, {'beta': 0.0043, 'lambda': 0.305}]
B57_GRADED = np.array([0.5, 1.0, 2.5, 4.0, 6.0, 6.0, 4.0, 2.5, 1.0, 0.5])


def _graded(widths) -> Mesh1D:
    w = np.asarray(widths, dtype=float)
    return Mesh1D(np.cumsum(w)-w/2, w, float(w.sum()))


def _explicit_block(mesh: Mesh1D, D: float, v: float, sa: float, nsf: float,
                    beta_t: float, omega: float) -> np.ndarray:
    """The FV operator written out: diagonal i omega/v + sigma_a - (1 -
    beta_T) nu_sigma_f, minus div(D grad) of a uniform D with face
    conductance D/(x_{i+1} - x_i) between neighbouring centres, divided by
    each cell's width; reflecting faces carry no current."""
    w, x = mesh.cell_widths, mesh.cell_centers
    n = w.size
    A = np.zeros((n, n), dtype=complex)
    A[np.arange(n), np.arange(n)] = 1j*omega/v+sa-(1.-beta_t)*nsf
    for i in range(n-1):
        t = D/(x[i+1]-x[i])
        A[i, i] += t/w[i]
        A[i+1, i+1] += t/w[i+1]
        A[i, i+1] -= t/w[i]
        A[i+1, i] -= t/w[i+1]
    return A


def _pattern(a) -> set:
    c = sp.coo_matrix(a)
    keep = c.data != 0
    return set(zip(c.row[keep].tolist(), c.col[keep].tolist()))


@pytest.mark.parametrize('label,mesh,pre,omega', [
    pytest.param(*c, id=c[0]) for c in (
        ('uniform-12-one-family', slab_1d(60., 12), B57_ONE, 37.5),
        ('graded-two-families', _graded(B57_GRADED), B57_TWO, 210.),
        ('uniform-no-precursors-dc', slab_1d(60., 12), [], 0.))])
def test_b57_neutron_block_is_the_explicit_one_group_operator(label, mesh, pre, omega):
    """T-B57: entries and sparsity pattern equal the explicit operator and
    the card's form coef*I - leakage(mesh, D), rtol 1e-14 (D = 1.3 cm, so a
    unit D, vacuum faces, full fission, the wrong harmonic sign, the first
    family's beta alone or a dropped imaginary part all show)."""
    nb = flowing.neutron_block(mesh, B57_MED, pre, omega)
    assert sp.issparse(nb) and nb.shape == (mesh.n_cells, mesh.n_cells)
    assert np.iscomplexobj(nb.toarray())
    beta_t = sum(p['beta'] for p in pre)
    ref = _explicit_block(mesh, 1.3, 2.2e5, 0.01, 0.0102, beta_t, omega)
    n = mesh.n_cells
    card = (1j*omega/2.2e5+0.01-(1.-beta_t)*0.0102)*np.eye(n) \
        - flowing.leakage(mesh, np.full(n, 1.3)).toarray()
    got = nb.toarray()
    assert _rel(got, ref) <= 1e-14, label
    assert _rel(got, card) <= 1e-14, label
    tri = {(i, j) for i in range(n) for j in (i-1, i, i+1) if 0 <= j < n}
    assert _pattern(nb) == tri == _pattern(ref), label


def test_b57_neutron_block_equals_the_coupled_block_neutron_rows():
    """The same operator from the multigroup FV builder: the first n rows
    and columns of the 1-group coupled_block (open inlet, u > 0) are its
    neutron block (flowing._neutron_block, a separate code path)."""
    for mesh, pre, omega in ((slab_1d(60., 12), B57_ONE, 37.5),
                             (_graded(B57_GRADED), B57_TWO, 210.)):
        n = mesh.n_cells
        cb = flowing.coupled_block(mesh, B57_MED, pre, omega).toarray()[:n, :n]
        assert _rel(flowing.neutron_block(mesh, B57_MED, pre, omega).toarray(), cb) <= 1e-14


def test_b57_neutron_block_multigroup_still_raises():
    med = dict(D=[1.45, 0.85], v=[1.8e7, 4.0e5], sigma_a=[2e-3, 1.73e-2],
               nu_sigma_f=[1e-3, 2.02e-2], u=20., scatter=[[0., 0.], [8.3e-3, 0.]],
               chi_prompt=[1., 0.])
    pre = [{'beta': [6.4e-3, 6.4e-3], 'chi': [1., 0.], 'lambda': 0.0784}]
    with pytest.raises(ValueError, match='neutron_block is 1-group; use coupled_block'):
        flowing.neutron_block(slab_1d(60., 12), med, pre, 1.)


# ==========================================================================
# B93: check_precursors at the entry of the scan and the two references
# ==========================================================================

# the TASK-20261007-04 r1 example (dominance review r1, REV-f5829ab-03 inputs)
A_MED = dict(D=1.3, v=2.2e5, sigma_a=0.005, nu_sigma_f=0.006, u=20.)
A_L = 300.
A_MESH = slab_1d(A_L, 30)
B93_1G = {
    'a-lambda-negative': ([{'beta': 4e-5, 'lambda': -0.08}], None, POS),
    'b-beta-negative': ([{'beta': -1e-3, 'lambda': 0.08}], None, POS),
    'c-sum-one': ([{'beta': 0.5, 'lambda': 0.08}, {'beta': 0.5, 'lambda': 0.5}], None, SUM),
    'c-one-family-beta-one': ([{'beta': 1.0, 'lambda': 0.08}], None, SUM),
    'bad-second-family': ([{'beta': 4e-5, 'lambda': 0.08}, {'beta': 1e-4, 'lambda': 0.}],
                          None, POS),
    'beta-nan': ([{'beta': float('nan'), 'lambda': 0.08}], None, POS),
    'lambda-zero-with-loop': ([{'beta': 4e-5, 'lambda': 0.}], 8.0, POS),
    # a family with beta = 0 (it adds no delayed neutrons) is checked too
    # (REV-5fc8c72-01): at 720b960 the scan returned 0.006000000000000223
    # for the first two and 0.005999860223505558 for the third
    'beta-zero-lambda-negative': ([{'beta': 0., 'lambda': -0.08}], None, POS),
    'beta-zero-lambda-zero': ([{'beta': 0., 'lambda': 0.}], None, POS),
    'beta-zero-second-family-lambda-negative': (
        [{'beta': 4e-5, 'lambda': 0.08}, {'beta': 0., 'lambda': -1.}], None, POS),
}


def _no_check(monkeypatch):
    monkeypatch.setattr(flowing, 'check_precursors', lambda precursors: None)


def _entries_1g(pre, loop, sup):
    return {
        'critical_sigma_a': lambda: flowing.critical_sigma_a(A_MED, pre, A_L, loop, 1.),
        'critical_nu_sigma_f': lambda: flowing.critical_nu_sigma_f(A_MED, pre, A_L, loop, 1.),
        'static': lambda: flowing.static_reference_cell_averages(A_MED, pre, A_L, loop, 1.,
                                                                 A_MESH),
        'static-supplied': lambda: flowing.static_reference_cell_averages(
            A_MED, pre, A_L, loop, 1., A_MESH, sigma_a=sup),
        'harmonic': lambda: flowing.harmonic_reference_cell_averages(
            A_MED, pre, A_MESH, 1.0, loop, 1., 1e-4),
        'harmonic-supplied': lambda: flowing.harmonic_reference_cell_averages(
            A_MED, pre, A_MESH, 1.0, loop, 1., 1e-4, sigma_a=sup),
    }


@pytest.mark.parametrize('case', sorted(B93_1G))
def test_b93_one_group_entries_refuse_invalid_precursors(case):
    """T-B93 (one group, default path): every entry raises exactly
    check_precursors' message, the references with and without a supplied
    sigma_a (0.0059995: within 1e-5 of the root the unchecked scan returns
    for (a), so (a)'s supplied calls returned at 720b960)."""
    pre, loop, msg = B93_1G[case]
    for label, call in _entries_1g(pre, loop, 0.0059995).items():
        with pytest.raises(ValueError) as ei:
            call()
        assert str(ei.value) == msg, (case, label, str(ei.value))


@pytest.mark.parametrize('case', ['a-lambda-negative', 'c-sum-one',
                                  'beta-zero-lambda-negative'])
def test_b93_supplied_root_is_refused_although_it_is_critical(case, monkeypatch):
    """The refusal of a supplied sigma_a is the entry check's alone: with
    check_precursors made a no-op the scan returns a root (case (a):
    0.005999535807125942 at 720b960; the beta = 0 family: the flat
    fundamental of a reflecting slab without delayed neutrons, sigma_a =
    nu_sigma_f = 0.006) and both references accept that sigma_a; with the
    check they raise its message."""
    pre, loop, msg = B93_1G[case]
    with monkeypatch.context() as mp:
        _no_check(mp)
        root = flowing.critical_sigma_a(A_MED, pre, A_L, loop, 1.)
        assert isinstance(root, float) and 0. < root
        st = flowing.static_reference_cell_averages(A_MED, pre, A_L, loop, 1., A_MESH,
                                                    sigma_a=root)
        assert st['sigma_a'] == root
        hr = flowing.harmonic_reference_cell_averages(A_MED, pre, A_MESH, 1.0, loop, 1., 1e-4,
                                                      sigma_a=root)
        assert np.all(np.isfinite(hr))
    if case == 'a-lambda-negative':
        assert abs(root/0.005999535807125942-1.) <= 1e-9
    if case == 'beta-zero-lambda-negative':
        assert abs(root/0.006-1.) <= 1e-9
    for label, call in _entries_1g(pre, loop, root).items():
        with pytest.raises(ValueError) as ei:
            call()
        assert str(ei.value) == msg, (case, label, str(ei.value))


# two groups (the shipped 2-G medium, 100 cm reflecting)
MED2 = dict(D=[1.45, 0.85], v=[1.8e7, 4.0e5], sigma_a=[2.0e-3, 1.73e-2],
            nu_sigma_f=[1.0e-3, 2.02e-2], u=20., scatter=[[0., 0.], [8.3e-3, 0.]],
            chi_prompt=[1., 0.])
L2 = 100.
MESH2 = slab_1d(L2, 20)
GOOD2 = {'beta': [6.4e-3, 6.4e-3], 'chi': [1., 0.], 'lambda': 0.0784}
B93_2G = {
    'beta-negative-open': ([dict(GOOD2, beta=[-1e-3, -1e-3])], None, POS),
    'beta-negative-second-loop': ([GOOD2, {'beta': [0., -1e-3], 'chi': [1., 0.],
                                           'lambda': 0.5}], 8.0, POS),
    'lambda-negative-open': ([dict(GOOD2, **{'lambda': -0.08})], None, POS),
    'sum-one-thermal-loop': ([dict(GOOD2, beta=[6.4e-3, 0.5]),
                              {'beta': [0., 0.5], 'chi': [1., 0.], 'lambda': 0.5}], 8.0, SUM),
    # beta = 0 in every group, lambda < 0 (REV-5fc8c72-01; at 720b960 both
    # scans returned the factor 1.0294523726)
    'beta-zero-second-lambda-negative-open': (
        [GOOD2, {'beta': [0., 0.], 'chi': [1., 0.], 'lambda': -0.08}], None, POS),
}


@pytest.mark.parametrize('case', sorted(B93_2G))
def test_b93_two_group_entries_refuse_on_both_steady_paths(case, monkeypatch):
    """T-B93 for G = 2: critical_sigma_a, critical_nu_sigma_f and the static
    reference, with steady='multiple_shooting' and the default, the static
    reference also with a supplied sigma_a that the unchecked
    multiple-shooting scan returns (at 720b960 the negative-beta scan
    returned such a root), raise check_precursors' message; so does the
    harmonic reference with a supplied sigma_a."""
    pre, loop, msg = B93_2G[case]
    with monkeypatch.context() as mp:
        _no_check(mp)
        try:
            f, sup = flowing.critical_sigma_a(MED2, pre, L2, loop, 1.,
                                              steady='multiple_shooting')
        except ValueError:          # no root for these data: any sigma_a will do
            sup = np.array(MED2['sigma_a'])
    calls = {}
    for steady in ('multiple_shooting', 'single_shooting'):
        kw = dict(steady=steady)
        calls.update({
            ('critical_sigma_a', steady): lambda kw=kw: flowing.critical_sigma_a(
                MED2, pre, L2, loop, 1., **kw),
            ('critical_nu_sigma_f', steady): lambda kw=kw: flowing.critical_nu_sigma_f(
                MED2, pre, L2, loop, 1., **kw),
            ('static', steady): lambda kw=kw: flowing.static_reference_cell_averages(
                MED2, pre, L2, loop, 1., MESH2, **kw),
            ('static-supplied', steady): lambda kw=kw: flowing.static_reference_cell_averages(
                MED2, pre, L2, loop, 1., MESH2, sigma_a=sup, **kw),
        })
    calls[('harmonic-supplied', 'single_shooting')] = \
        lambda: flowing.harmonic_reference_cell_averages(MED2, pre, MESH2, 1.0, loop, 1.,
                                                         1e-4, sigma_a=sup)
    for label, call in calls.items():
        with pytest.raises(ValueError) as ei:
            call()
        assert str(ei.value) == msg, (case, label, str(ei.value))


def test_b93_two_group_unchecked_multiple_shooting_scan_returned_a_root(monkeypatch):
    """The two-group negative-beta case is a real refusal, not a failure
    elsewhere: without the entry check the multiple-shooting scan returns
    a root (as it did at 720b960) and the static reference accepts it."""
    pre, loop, _ = B93_2G['beta-negative-open']
    _no_check(monkeypatch)
    f, sup = flowing.critical_sigma_a(MED2, pre, L2, loop, 1., steady='multiple_shooting')
    assert 1.0 < f < 1.1
    st = flowing.static_reference_cell_averages(MED2, pre, L2, loop, 1., MESH2, sigma_a=sup,
                                                steady='multiple_shooting')
    assert np.array_equal(st['sigma_a'], sup)


def test_b93_valid_precursors_unchanged_bit_for_bit(monkeypatch):
    """Valid data: the entry check changes nothing. Each call gives the
    same doubles with check_precursors made a no-op."""
    pre1 = [{'beta': 0.0064, 'lambda': 0.0784}, {'beta': 0.0011, 'lambda': 1.2}]
    med1 = dict(D=1.3, v=2.2e5, sigma_a=0.01, nu_sigma_f=0.0102, u=20.)
    m1 = slab_1d(60., 12)

    def run():
        out = [flowing.critical_sigma_a(med1, pre1, 60., 8.0, 1.)]
        st = flowing.static_reference_cell_averages(med1, pre1, 60., 8.0, 1., m1)
        out += [st['sigma_a'], st['phi0'], st['C0']]
        out.append(flowing.harmonic_reference_cell_averages(med1, pre1, m1, 3.0, 8.0, 1., 1e-4))
        f, sa = flowing.critical_sigma_a(MED2, [GOOD2], L2, 8.0, 1.,
                                         steady='multiple_shooting')
        out += [f, sa]
        return out
    checked = run()
    _no_check(monkeypatch)
    unchecked = run()
    for a, b in zip(checked, unchecked):
        assert np.array_equal(np.asarray(a), np.asarray(b))


# ==========================================================================
# B118: msrnoise.uinf missing keys
# ==========================================================================

U_MED = dict(D=0.33, v=2.2e5, sigma_a=0.01, nu_sigma_f=0.0101, u=1.)
U_PRE = [{'beta': 0.0065, 'lambda': 0.1}]
U_MESH = slab_1d(300., 30)


def _uinf_calls(med, pre, faces=REFL) -> dict:
    return {
        'critical_nu_sigma_f': lambda: uinf.critical_nu_sigma_f(med, pre, 300., 400., **faces),
        'static_reference_cell_averages': lambda: uinf.static_reference_cell_averages(
            med, pre, 300., 400., U_MESH, **faces),
        'point_source_response': lambda: uinf.point_source_response(
            med, pre, 300., 400., [10., 150.], 75., 1.0, group=0, **faces),
        'green_function': lambda: uinf.green_function(
            med, pre, 300., 400., [10., 150.], 75., 1.0, form='D', group=0, **faces),
        'propagating_reference_cell_averages': lambda: uinf.propagating_reference_cell_averages(
            med, pre, U_MESH, 1.0, 400., {'sigma_a': 1e-3}, k=0.01, **faces),
    }


@pytest.mark.parametrize('key', ['D', 'v', 'sigma_a', 'nu_sigma_f', 'u'])
def test_b118_missing_medium_key_is_a_named_value_error(key):
    """T-B118: a medium without `key`, each public function: ValueError,
    'uinf.<function>: ', the key's repr and the word medium."""
    med = {k: v for k, v in U_MED.items() if k != key}
    for name, call in _uinf_calls(med, U_PRE).items():
        with pytest.raises(ValueError) as ei:
            call()
        msg = str(ei.value)
        assert msg.startswith(f'uinf.{name}: '), msg
        assert repr(key) in msg and 'medium' in msg, msg


@pytest.mark.parametrize('key', ['beta', 'lambda'])
def test_b118_missing_precursor_key_is_a_named_value_error(key):
    """The same for a precursor family (the second one) without `key`."""
    pre = U_PRE+[{k: v for k, v in {'beta': 0.001, 'lambda': 1.0}.items() if k != key}]
    for name, call in _uinf_calls(U_MED, pre).items():
        with pytest.raises(ValueError) as ei:
            call()
        msg = str(ei.value)
        assert msg.startswith(f'uinf.{name}: '), msg
        assert repr(key) in msg and 'precursor' in msg, msg


def test_b118_missing_faces_are_type_errors():
    """A missing required argument stays Python's TypeError (the module
    docstring): the keyword-only faces of every public function."""
    for face in ({'left': 'reflecting'}, {'right': 'reflecting'}, {}):
        for name, call in _uinf_calls(U_MED, U_PRE, faces=face).items():
            with pytest.raises(TypeError):
                call()


def test_b118_keyerror_raised_elsewhere_is_not_converted():
    """Only the medium and precursor reads are converted (card B118): a
    KeyError from elsewhere, here a caller's precursor iterable, reaches
    the caller unchanged, from every public function."""
    def families():
        yield dict(U_PRE[0])
        raise KeyError('from the caller')
    for name in _uinf_calls(U_MED, U_PRE):
        with pytest.raises(KeyError, match='from the caller'):
            _uinf_calls(U_MED, families())[name]()


# ==========================================================================
# B49: the dominance refusal's wording
# ==========================================================================

def test_b49_dominance_refusal_says_can_show_none():
    """A root above the walk's (the 'above' clause): two roots closer than
    the final cell CAN show no sign change; the pinned substring stays."""
    res = dict(scale=0.1+1.1e-4*1.2, mesh_difference=3e-6, top=1.2, levels=1,
               scales=[0.1, 0.1], unknowns=1000)
    msg = flowing._dominance_refusal(0.1, 0.01, res)
    assert 'a root lies above' in msg, msg
    assert 'closer than its final cell of 5.9e-06 (relative) can show none' in msg, msg


# ==========================================================================
# B119: the P4c-U survivors VM4b, VM10, VM10b, VM12, VM16, VM17, VM26
# ==========================================================================

def _crit_1g(sa: float, beta: float, L: float, loop: float) -> float:
    """Critical nu_sigma_f of the uniform reflecting u = infinity slab, one
    group: the flat fundamental, whose precursors (uniform over T = L +
    loop) put the fraction L/T of the delayed neutrons back into the core:
    sigma_a = nu_sigma_f (1 - beta + beta L/T)."""
    return sa/(1.-beta+beta*L/(L+loop))


def _crit_2g_factor(med: dict, pre: list, L: float, loop: float) -> float:
    """Critical common nu_sigma_f factor s of the uniform reflecting
    u = infinity slab, G groups: the flat flux solves A phi = s F phi with
    A = diag(sigma_a + out-scatter) - in-scatter (scatter[g][h] from h to
    g; self-scatter neither removes nor adds) and F = chi_p ((1 - beta)
    nu_sigma_f)^T + (L/T) sum_i chi_i (beta_i nu_sigma_f)^T; the
    fundamental is s = 1/(largest eigenvalue of A^-1 F)."""
    sa, nsf = np.array(med['sigma_a'], float), np.array(med['nu_sigma_f'], float)
    S, chi = np.array(med['scatter'], float), np.array(med['chi_prompt'], float)
    G = sa.size
    betas = np.array([np.broadcast_to(np.asarray(p['beta'], float), (G,)) for p in pre])
    chis = np.array([p['chi'] for p in pre], float)
    off = S-np.diag(np.diag(S))
    A = np.diag(sa+off.sum(axis=0))-off
    F = np.outer(chi, (1.-betas.sum(axis=0))*nsf)
    F = F+sum(np.outer(chis[i], betas[i]*nsf) for i in range(len(pre)))*L/(L+loop)
    return float(1./np.linalg.eigvals(np.linalg.solve(A, F)).real.max())


@pytest.mark.parametrize('factor', [3.0, 3.9, 0.3])
def test_vm16_critical_factor_anywhere_on_the_grid_one_group(factor):
    """VM16 (grid capped at 2) and a lower bound raised: the scan finds a
    critical factor of 3.0, 3.9 or 0.3 (the grid is [0.25, 4]), to 1e-11
    of the closed form (measured 3.0e-14 to 4.9e-14, both kernels)."""
    sa, beta, L, loop = 0.01, 0.0065, 100., 100.
    nc = _crit_1g(sa, beta, L, loop)
    med = dict(D=1.3, v=2.2e5, sigma_a=sa, nu_sigma_f=nc/factor, u=1.)
    got = uinf.critical_nu_sigma_f(med, [{'beta': beta, 'lambda': 0.08}], L, loop, **REFL)
    assert abs(got/nc-1.) <= 1e-11


# a two-group slab with upscatter, a prompt spectrum unlike either family's
# chi and two families (the test_uinf R2 data, here with reflecting faces)
R2 = dict(D=[1.4, 0.6], v=[1.5e7, 3.0e5], sigma_a=[0.004, 0.02], nu_sigma_f=[0.003, 0.03],
          u=1.0, scatter=[[0.0, 0.0015], [0.012, 0.0]], chi_prompt=[0.75, 0.25])
R2_PRE = [{'beta': [0.002, 0.003], 'chi': [0.5, 0.5], 'lambda': 0.08},
          {'beta': [0.004, 0.001], 'chi': [0.25, 0.75], 'lambda': 1.5}]
R2_L, R2_LOOP = 120., 80.


def test_vm16_critical_factor_above_two_two_groups():
    """VM16 in two groups: a medium 3.3 below critical (closed form)."""
    s0 = _crit_2g_factor(R2, R2_PRE, R2_L, R2_LOOP)
    med = dict(R2, nu_sigma_f=list(np.array(R2['nu_sigma_f'])*s0/3.3))
    s, nsf = uinf.critical_nu_sigma_f(med, R2_PRE, R2_L, R2_LOOP, **REFL)
    assert abs(s/3.3-1.) <= 1e-11
    assert _rel(nsf, np.array(R2['nu_sigma_f'])*s0) <= 1e-11


def test_vm12_self_scatter_neither_removes_nor_adds():
    """VM12 (self-scatter counted as out-scatter): with scatter[g][g] =
    0.05, 0.07 the critical factor is the closed form's, which has no
    self-scatter, to 1e-11 (so is the out-scatter of the upscatter medium,
    a column sum), and the point-source response equals the one without
    self-scatter to 1e-11 (measured 5.1e-15 and 2.0e-15; the P4c-U
    verifier measured 7.7e-14 on its medium)."""
    selfs = dict(R2, scatter=[[0.05, 0.0015], [0.012, 0.07]])
    s0 = _crit_2g_factor(R2, R2_PRE, R2_L, R2_LOOP)
    s, _ = uinf.critical_nu_sigma_f(selfs, R2_PRE, R2_L, R2_LOOP, **REFL)
    assert abs(s/s0-1.) <= 1e-11
    s_plain, _ = uinf.critical_nu_sigma_f(R2, R2_PRE, R2_L, R2_LOOP, **REFL)
    assert abs(s_plain/s0-1.) <= 1e-11
    sub = lambda m: dict(m, nu_sigma_f=list(np.array(m['nu_sigma_f'])*0.8*s0))  # noqa: E731
    x = np.linspace(0., R2_L, 13)
    for group in (0, 1):
        a = uinf.point_source_response(sub(selfs), R2_PRE, R2_L, R2_LOOP, x, 37.5, 2.0,
                                       group=group, **REFL)
        b = uinf.point_source_response(sub(R2), R2_PRE, R2_L, R2_LOOP, x, 37.5, 2.0,
                                       group=group, **REFL)
        for key in ('phi', 'J', 'C'):
            assert _rel(a[key], b[key]) <= 1e-11, (group, key)


def _prop_1g(D, v, sa, beta, lam, L, loop, omega, k, dsa, dnsf, edges, x) -> dict:
    """Closed form of the 1-group u = infinity propagating response about
    the critical reflecting slab (closed circuit T = L + loop): with
    phi0 = 1/(nu_sigma_f L) (unit production), s = i omega,
    a = s/v + sigma_a - (1 - beta) nu_sigma_f, c = lambda/((lambda + s) T),
    D phi'' = a phi - c K + b exp(-i k x), b = (dsa - (1 - beta) dnsf) phi0,
    K = beta nu_sigma_f int phi + beta dnsf phi0 int exp(-i k x) (the
    msrnoise.uinf module docstring's equations), phi'(0) = phi'(L) = 0:
    phi = P exp(-i k x) + c K/a + alpha cosh(kappa x) + gamma cosh(kappa (L - x)),
    P = -b/(a + D k^2), kappa^2 = a/D. Returns the cell averages over
    edges, the point values at x, and C = K/((lambda + s) T)."""
    T = L+loop
    nc = _crit_1g(sa, beta, L, loop)
    phi0 = 1./(nc*L)
    s = 1j*omega
    a = s/v+sa-(1.-beta)*nc
    c = lam/((lam+s)*T)
    P = -(dsa-(1.-beta)*dnsf)*phi0/(a+D*k*k)
    E = L if k == 0 else (1.-np.exp(-1j*k*L))/(1j*k)
    kap = np.sqrt(a/D+0j)
    kap = kap if kap.real > 0 else -kap
    K = (beta*nc*P*E*(1.+k*k/kap**2)+beta*dnsf*phi0*E)/(1.-beta*nc*c*L/a)
    c0 = c*K/a
    al = 1j*k*P*np.exp(-1j*k*L)/kap          # times cosh(kappa x)/sinh(kappa L)
    ga = -1j*k*P/kap                         # times cosh(kappa (L - x))/sinh(kappa L)
    q = np.exp(-2.*kap*L)

    def ch(y):                               # cosh(kappa y)/sinh(kappa L), no overflow
        return (np.exp(kap*(y-L))+np.exp(-kap*(y+L)))/(1.-q)

    def sh(y):                               # sinh(kappa y)/sinh(kappa L)
        return (np.exp(kap*(y-L))-np.exp(-kap*(y+L)))/(1.-q)
    xl, xr = edges[:-1], edges[1:]
    w = xr-xl
    avg_e = np.ones(w.size)+0j if k == 0 else (np.exp(-1j*k*xl)-np.exp(-1j*k*xr))/(1j*k*w)
    av = P*avg_e+c0+al*(sh(xr)-sh(xl))/(kap*w)+ga*(sh(L-xl)-sh(L-xr))/(kap*w)
    px = P*np.exp(-1j*k*x)+c0+al*ch(x)+ga*ch(L-x)
    return dict(phi=av, phi_x=px, C=K*c/lam, nc=nc)


@pytest.mark.parametrize('omega,dsa,dnsf', [(1e7, 1e-3, 0.), (1e7, 0., 1e-3),
                                            (1.0, 1e-3, 0.)])
def test_vm17_propagating_response_at_high_omega(omega, dsa, dnsf):
    """VM17 (the propagating layout from the steady matrix's rate only): at
    1e7 rad/s (D = 1.3 cm, v = 2.2e5 cm/s: Re kappa = 4.2 /cm against the
    steady 0.005 /cm, so 10 cm steady segments grow by e^42) the response
    equals the closed form to 1e-9 (measured at most 1.7e-13 on both
    kernels; VM17 refuses it with an estimate of 3e17 to 2e19: 8.5e18 and
    2.2e19 on SkylakeX, 6.1e17 and 2.9e17 on Haswell, for the sigma_a and
    nu_sigma_f forcing, at 1, 4 and 6 threads); 1 rad/s is the
    near-critical control (1.1e-11)."""
    D, v, sa, beta, lam, L, loop = 1.3, 2.2e5, 0.01, 0.0065, 0.08, 100., 100.
    m = slab_1d(L, 25)
    edges = np.concatenate([[0.], np.cumsum(m.cell_widths)])
    x = np.linspace(0., L, 21)
    t = _prop_1g(D, v, sa, beta, lam, L, loop, omega, 0.05, dsa, dnsf, edges, x)
    med = dict(D=D, v=v, sigma_a=sa, nu_sigma_f=t['nc'], u=1.)
    r = uinf.propagating_reference_cell_averages(
        med, [{'beta': beta, 'lambda': lam}], m, omega, loop,
        {'sigma_a': dsa, 'nu_sigma_f': dnsf}, k=0.05, x=x, **REFL)
    assert _rel(r['phi'], t['phi']) <= 1e-9
    assert _rel(r['phi_x'], t['phi_x']) <= 1e-9
    assert abs(r['C'][0]/t['C']-1.) <= 1e-9
    assert r['error_estimate'] <= 1e-9


def _spy(monkeypatch, name: str) -> list:
    seen: list = []
    real = getattr(uinf, name)

    def spy(a, b):
        seen.append((np.array(a), np.array(b)))
        return real(a, b)
    monkeypatch.setattr(uinf, name, spy)
    return seen


def _has_column(block: np.ndarray, target, tol: float = 1e-12) -> bool:
    target = np.asarray(target)
    return any(_rel(block[:, c], target) <= tol for c in range(block.shape[1]))


R2_X = np.array([3.3, 41.7, 77.7, 101.1, 119.0])
R2_MESH = slab_1d(R2_L, 24)


def _r2_critical() -> float:
    s, _ = uinf.critical_nu_sigma_f(R2, R2_PRE, R2_L, R2_LOOP, **REFL)
    return s


def test_vm4b_propagating_estimate_compares_flux_and_precursors(monkeypatch):
    """VM4b (the propagating estimate over the flux columns only): the one
    _component_discrepancy call compares two equally shaped arrays whose
    rows at the points x hold every returned component, each group's
    phi_x and each family's C_x times (lambda_i + i omega) T (the state's
    K), and whose other rows are cell averages of the returned phi
    (first and last cell among them)."""
    s = _r2_critical()
    omega, T = 3.0, R2_L+R2_LOOP
    seen = _spy(monkeypatch, '_component_discrepancy')
    r = uinf.propagating_reference_cell_averages(
        R2, R2_PRE, R2_MESH, omega, R2_LOOP, {'sigma_a': [1e-3, 2e-3], 'nu_sigma_f': 1e-3},
        k=0.03, x=R2_X, nu_sigma_f_factor=s, **REFL)
    assert len(seen) == 1
    a, b = seen[0]
    assert a.shape == b.shape and a.shape[0] > R2_X.size
    tail, head = a[-R2_X.size:], a[:-R2_X.size]
    for g in range(2):
        assert _has_column(tail, r['phi_x'][g]), g
    for i, p in enumerate(R2_PRE):
        assert _has_column(tail, r['C_x'][i]*(p['lambda']+1j*omega)*T), i
    cells = {j for row in head for j in range(R2_MESH.n_cells)
             if _rel(row[:2], r['phi'][:, j]) <= 1e-12}
    assert {0, R2_MESH.n_cells-1} <= cells


@pytest.mark.parametrize('omega', [2.0, 300.0])
def test_vm10_point_source_estimate_compares_flux_current_and_precursors(omega, monkeypatch):
    """VM10 / VM10b (the point-source estimate over the fluxes only): the
    one _component_discrepancy call compares arrays whose rows at the
    points x hold each group's phi and J and each family's C times
    (lambda_i + i omega) T."""
    s = _r2_critical()
    med = dict(R2, nu_sigma_f=list(np.array(R2['nu_sigma_f'])*0.9*s))
    T = R2_L+R2_LOOP
    seen = _spy(monkeypatch, '_component_discrepancy')
    r = uinf.point_source_response(med, R2_PRE, R2_L, R2_LOOP, R2_X, 37.5, omega, group=1,
                                   **REFL)
    assert len(seen) == 1
    a, b = seen[0]
    assert a.shape == b.shape
    tail = a[-R2_X.size:]
    for g in range(2):
        assert _has_column(tail, r['phi'][g]), ('phi', g)
        assert _has_column(tail, r['J'][g]), ('J', g)
    for i, p in enumerate(R2_PRE):
        assert _has_column(tail, r['C'][i]*(p['lambda']+1j*omega)*T), ('C', i)


def test_vm26_static_estimate_covers_the_sampled_cells_and_x(monkeypatch):
    """VM26 (the static estimate over the probe points only): the one
    _shape_discrepancy call of a static reference with a supplied factor
    stacks the 401 probe rows, cell averages proportional to the returned
    phi0 (first and last cell among them) and, last, rows proportional to
    the returned phi_x at the points x (one common factor: the compared
    state is not yet normalized)."""
    s = _r2_critical()
    seen = _spy(monkeypatch, '_shape_discrepancy')
    r = uinf.static_reference_cell_averages(R2, R2_PRE, R2_L, R2_LOOP, R2_MESH,
                                            nu_sigma_f_factor=s, x=R2_X, **REFL)
    assert len(seen) == 1
    a, b = seen[0]
    assert a.shape == b.shape and a.shape[1] == 2
    nx = R2_X.size
    assert a.shape[0] > 401+nx
    tail = a[-nx:]
    j = np.unravel_index(int(np.argmax(np.abs(r['phi_x']))), r['phi_x'].shape)
    scale = tail[j[1], j[0]]/r['phi_x'][j]
    assert _rel(tail/scale, r['phi_x'].T) <= 1e-11
    mid = a[401:-nx]/scale
    cells = set()
    for row in mid:
        hit = [c for c in range(R2_MESH.n_cells) if _rel(row, r['phi0'][:, c]) <= 1e-11]
        assert hit, row
        cells.update(hit)
    assert {0, R2_MESH.n_cells-1} <= cells
