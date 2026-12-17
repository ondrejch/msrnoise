"""Exact infinite fuel speed (u = infinity) path for the flowing-fuel slab.

TASK-20261003-01 P4c-U (card addendum "P4c addendum - the u = infinity
method after P4b", U.4). The finite-u multiple-shooting path of
``msrnoise.flowing`` carries the precursor balance in rows that scale like
1/u, so its precision falls like u (the reach guard ``_MS_REACH_Q`` refuses
it above ~2e8 cm/s on the Jonsson & Pazsit media, and
``point_source_response`` is off by 1.5e-6 to 1.1e-4 at u = 1e7 cm/s). A
Richardson limit u_R -> infinity inside that reach cannot hold 1e-6 at
1e-3 rad/s (card U.1). This module solves the u = infinity limit itself,
exactly, with no u at all.

Model (S021 Eqs. (12)-(13) and their dynamic form; lecture Eqs. (8.20)-
(8.26), (8.77)-(8.80) for one group). At infinite speed a precursor family
is mixed uniformly over the whole circuit, the core of length L
(``length``) and the external loop (``loop_length``), T = L + loop_length.
Its circuit balance at s = i omega (convention exp(+i omega t)) is

    (lambda_i + s) T C_i = int_0^L sum_h beta_ih nu_sigma_f,h phi_h dx,

and its in-core delayed source lambda_i chi_ig C_i is uniform. The neutron
rows are those of ``flowing._a_matrix``: J = +D phi', the prompt neutrons
born with the medium's prompt spectrum chi_prompt from the prompt part
(1 - beta_h) nu_sigma_f,h of each fissioning group h (beta_h = sum_i
beta_ih), the delayed ones with each family's chi_i. The state is
(phi_g, J_g, I_i, K_i), K_i = (lambda_i + s) T C_i the circuit balance's
left side (the precursor density scaled so that it stays O(I_i) at every
omega; C_i itself falls like 1/omega and would carry the roundoff of the
O(1) flux components, e.g. 8e-6 relative at 1e4 rad/s on the S021 fast
system):

    phi_g' = J_g/D_g,
    J_g'   = (s/v_g + sigma_a,g + out-scatter_g) phi_g
             - sum_{h != g} scatter[g, h] phi_h
             - chi_prompt,g sum_h (1 - beta_h) nu_sigma_f,h phi_h
             - sum_i lambda_i chi_ig K_i/((lambda_i + s) T) - q_g,
    I_i'   = sum_h beta_ih nu_sigma_f,h phi_h          (the running production),
    K_i'   = 0                                         (uniform),

with the boundary rows: per group the face rows of
``flowing._face_component`` (J_g = 0 on a reflecting face, phi_g = 0 on a
zero_flux face), I_i(0) = 0, and the closure K_i(L) - I_i(L) = 0, i.e.
(lambda_i + s) T C_i - I_i(L) = 0; the returned C_i is K_i/((lambda_i +
s) T). There is no return
fraction: at infinite speed any r < 1 empties the circuit. An open inlet
(``loop_length=None``) has C_i = 0: the delayed neutrons leave the core and
are lost, the prompt term keeps (1 - beta_h). The I and C states of such a
family are then identically zero and are eliminated (exactly), as are those
of a family with beta = 0 in every group; their returned C is exactly 0.
The medium's salt speed ``u`` is validated by ``flowing._group_arrays`` but
not used anywhere here.

Numerics: multiple shooting on the segments of ``flowing._ms_layout``
(at most min(10 cm, 6/rate) each, rate = max|Re eig(A)|, so no segment
amplifies roundoff by more than e^6), one sparse LU of the node system
(``flowing._ms_matrix``); the transition matrices' K rows are the exact
identity rows. A point source at x0 is the jump [J_group] = -strength on
the node at x0 (x0 splits the slab into two pieces). Every result carries
an estimate: the same problem re-solved with every segment halved
(refine 2), 1.25 x (``flowing._NULL_EST_FACTOR``) the discrepancy, refused
above ``flowing._NULL_TOL`` = 1e-3 (ValueError, "numerically
undetermined").

Since TASK-20261023-01 P2 the dynamic responses (``point_source_response``,
``green_function`` and ``propagating_reference_cell_averages``) also carry
a near-critical low-frequency guard, after that estimate: the same refine-1
solve is repeated with nu_sigma_f scaled by 1 + 2**-32 (for the propagating
forcing only its dynamic block A_omega; the steady state, the forcing block
and the segment layout are unchanged) and S = D(a', a)/h is the per-column
max |a' - a| / max |a| of the estimate's own rows and columns, worst column,
divided by h = 2**-32. When 100 eps S > 1e-6 (eps = numpy.finfo(float).eps;
S_max = 4.5036e7) or S is not finite, the response is refused
(ValueError, "too close to criticality"): the segment-halving estimate
compares two layouts at the same doubles, so the rounding of the
coefficients and of the solve, which the sensitivity amplifies, passes
unseen. This is in effect a frequency floor scaling with the system's own
effective generation time. An accepted call returns the same values as
before the guard.

Criticality (``critical_nu_sigma_f``): sigma_a is fixed and every group's
nu_sigma_f is multiplied by one common factor s (the literature's rule).
The factor walks UP the grid np.linspace(0.25, 4, 1501) on the sign of the
det of the steady (s = 0) multiple-shooting system (from the SuperLU
factors; independent of the segment count); a sign change or an exact zero
is bisected to a relative width ``flowing._MS_ROOT_RTOL`` = 1e-13 and the
midpoint judged on its null state: the refine-1 vs refine-2 per-group flux
shape discrepancy (``flowing._shape_discrepancy``) at the 401 probe points
(``flowing._probe_x``), x 1.25, undetermined above 1e-3, and positive by
``flowing._ms_positive`` (in every group the interior flux above the
estimate times the group's maximum, the outward slope on a zero_flux
face). A larger s is more reactive, so walking up the first determined
positive root is the fundamental (the smallest positive-state root);
determined roots that are not positive are skipped; an undetermined root
met first, or no positive root, raises ValueError.

Steady states are normalized to unit fission production, sum_g int
nu_sigma_f,g phi0_g dx = 1 (the scaled nu_sigma_f), as in ``flowing``.

Scope (owner OQ-P4c-2): a uniform slab (no regions), reflecting or
zero_flux faces, a closed circuit (return fraction 1) or an open inlet,
neutron point sources, sigma_a and nu_sigma_f propagating forcing. No
velocity forcing (undefined at infinite speed), no precursor-row sources,
no return fraction r < 1. Every refusal of an argument's value is a
ValueError whose message starts with ``uinf.<function>:``, a missing
medium or precursor key included (the message names the key); a missing
required argument (such as the keyword-only faces ``left`` / ``right``,
or ``form`` of ``green_function``) is Python's TypeError, and an
argument of the wrong type can also raise a bare TypeError, without the
prefix (e.g. a medium or precursor family that is not a mapping, such as
None or a list, precursors that are not iterable, or D = {}).
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import splu

from .mesh import Mesh1D
from .operators import check_precursors
from .flowing import (_CRIT_RTOL, _MS_DENSE_MAX, _MS_GROWTH, _MS_MAX_SEGS,
                      _MS_ROOT_RTOL, _NULL_EST_FACTOR, _NULL_TOL, _brackets,
                      _component_discrepancy, _estimate_text, _expm_bc,
                      _face_component, _green_form, _group_arrays,
                      _growth_rate, _ms_cells, _ms_layout, _ms_matrix,
                      _ms_points, _ms_positive, _perm_parity,
                      _precursor_arrays, _probe_x, _sampled_cells,
                      _shape_discrepancy, _source_kind)

__all__ = ['UINF_FORCING', 'critical_nu_sigma_f', 'static_reference_cell_averages',
           'point_source_response', 'green_function',
           'propagating_reference_cell_averages']

UINF_FORCING = ('sigma_a', 'nu_sigma_f')

# the common nu_sigma_f factors walked upward by the criticality scan (the
# multigroup grid of flowing, flowing._ms_scan, walked the other way: there
# the factor multiplies sigma_a, and a smaller one is more reactive)
_GRID = (0.25, 4.0, 1501)

# Near-critical low-frequency guard of the dynamic responses (TASK-20261023-01
# P2; backlog B117). Near criticality a dynamic response goes like
# 1/(rho + i omega Lambda_eff); the refine-2 estimate compares two layouts at
# the same doubles, so the rounding of the coefficients (the inputs and the
# derived sums) and the solve roundoff the two layouts share are reactivity-
# like relative perturbations of size eps that the estimate does not see.
# The guard measures the response's own sensitivity to the fission rate: one
# more refine-1 solve of the same problem with nu_sigma_f scaled by 1 + h,
# h = 2**-32 (an exact double), on the refine-1 segment layout (its rate is
# passed, so the layout does not move), and
#
#     S = D(a', a)/h,
#
# where D is the per-column metric of flowing._component_discrepancy
# (max |a' - a| / max |a| per column, worst column, inf on a non-finite
# value), a the refine-1 values the estimate uses and a' the perturbed ones,
# on the estimate's own rows and columns: the 401 probe points plus x and the
# columns phi_g, J_g and K_k for a point source, the sampled cells plus x and
# the columns phi_g and K_k for the propagating forcing. The hidden term is
# bounded by _LOWW_C eps S with _LOWW_C = 100 (the probes' err/(eps S) <= 29,
# rounded up to the next power of ten; input rounding adds about eps/2 per
# coefficient); above _LOWW_TOL = 1e-6 (the U3 bound on every estimate of
# record) the response is refused (ValueError), exactly 1e-6 accepted, and a
# non-finite S (the perturbed solve failed or gave a non-finite value) is
# always refused. S_max = _LOWW_TOL/(_LOWW_C eps) = 4.5036e7; h S = 1.0 % at
# S_max, so S is accurate to about 1 % at the threshold and the finite-
# difference ceiling 1/h = 4.3e9 is only reached far beyond it. The guard
# acts after the estimate refusal (so every call refused today is refused
# with today's message), only in point_source_response and green_function
# (both through _point_source) and in propagating_reference_cell_averages;
# an accepted call's returned values are unchanged. The sensitivity helper
# does not call the module attribute _component_discrepancy, whose spies see
# one call per response (tests/test_backlog_20261011_numerics.py).
_LOWW_C = 100.0
_LOWW_TOL = 1e-6
_LOWW_H = 2.0**-32


# ---------------------------------------------------------------------------
# validation and the model
# ---------------------------------------------------------------------------

@contextmanager
def _named(name: str):
    """Every ValueError raised inside names the public function."""
    try:
        yield
    except ValueError as e:
        msg = str(e)
        if msg.startswith('uinf.'):
            raise
        raise ValueError(f'uinf.{name}: {msg}') from None


def _length_arg(length) -> float:
    if isinstance(length, bool):
        raise ValueError('length must be a finite positive number (cm)')
    L = float(length)
    if not (np.isfinite(L) and L > 0.):
        raise ValueError(f'length = {length!r} must be finite and positive (cm)')
    return L


def _loop_arg(loop_length) -> float | None:
    """None (open inlet) or a finite loop length >= 0 (cm)."""
    if loop_length is None:
        return None
    if isinstance(loop_length, bool) or np.iscomplexobj(loop_length):
        raise ValueError('loop_length must be None (open inlet) or a finite real '
                         'length >= 0 (cm)')
    ll = float(loop_length)
    if not (np.isfinite(ll) and ll >= 0.):
        raise ValueError(f'loop_length = {loop_length!r} must be None (an open inlet: '
                         'the delayed neutrons are lost) or finite and >= 0 (cm; the '
                         'closed circuit is T = length + loop_length long)')
    return ll


def _key(e: KeyError) -> str:
    """repr of a KeyError's missing key."""
    return repr(e.args[0]) if e.args else '(unnamed)'


def _model(medium: dict, precursors: list[dict], length, loop_length,
           left: str, right: str) -> dict:
    """Validated inputs: the medium's group arrays (flowing._group_arrays;
    its u is not used), the precursor arrays, faces (flowing._expm_bc), L,
    the circuit length T (None for an open inlet) and the families kept as
    states (those with beta > 0 in some group, on a closed circuit). A
    missing medium or precursor key (a KeyError of these reads) is refused
    as a ValueError naming the key (prefixed by _named)."""
    try:
        p = _group_arrays(medium)
    except KeyError as e:
        raise ValueError(f'medium has no key {_key(e)} (required: D, v, sigma_a, '
                         'nu_sigma_f, u)') from None
    G = p['G']
    precursors = list(precursors)
    try:
        check_precursors(precursors)
        betas, chis = _precursor_arrays(precursors, G)
        lambdas = np.array([float(pr['lambda']) for pr in precursors])
    except KeyError as e:
        raise ValueError(f'a precursor family has no key {_key(e)} (required: '
                         'beta, lambda)') from None
    L = _length_arg(length)
    ll = _loop_arg(loop_length)
    bc = _expm_bc(left, right)
    T = None if ll is None else L+ll
    kept = [] if T is None else [i for i in range(len(precursors))
                                 if np.any(betas[i] > 0.)]
    return dict(p=p, G=G, C=len(precursors), betas=betas, chis=chis,
                lambdas=lambdas, births=betas.sum(axis=0), L=L, T=T, bc=bc,
                kept=kept, n=2*G+2*len(kept))


def _require_fission(m: dict) -> None:
    if not np.any(m['p']['nu_sigma_f'] > 0.):
        raise ValueError('nu_sigma_f is zero in every group: no fission source, so '
                         'there is no critical fundamental mode')


def _factor_arg(factor) -> float:
    if isinstance(factor, bool) or np.iscomplexobj(factor):
        raise ValueError('nu_sigma_f_factor must be a finite positive real number')
    s = float(factor)
    if not (np.isfinite(s) and s > 0.):
        raise ValueError(f'nu_sigma_f_factor = {factor!r} must be finite and positive')
    return s


def _points_arg(x, L: float) -> np.ndarray:
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    if xs.ndim != 1 or not np.all(np.isfinite(xs)) or np.any(xs < 0.) \
            or np.any(xs > L):
        raise ValueError(f'x must be finite points in [0, {L:g}]')
    return xs


def _mesh_arg(mesh, L: float) -> Mesh1D:
    if not isinstance(mesh, Mesh1D):
        raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
    if abs(float(mesh.length)-L) > 1e-12*L:
        raise ValueError(f'mesh length {mesh.length:g} differs from length {L:g}')
    return mesh


def _flux(m: dict) -> list[int]:
    return [2*g for g in range(m['G'])]


def _cidx(m: dict) -> list[int]:
    """State indices of the kept families' K = (lambda + s) T C."""
    G, ck = m['G'], len(m['kept'])
    return [2*G+ck+k for k in range(ck)]


def _c_scale(m: dict, omega: float) -> list[complex]:
    """1/((lambda_k + i omega) T) of the kept families: C_k = K_k times it."""
    return [1./((m['lambdas'][i]+1j*omega)*m['T']) for i in m['kept']]


def _a(m: dict, factor: float, omega: float) -> np.ndarray:
    """The constant-coefficient matrix of the state (phi_g, J_g, I_k, K_k)
    (k over the kept families, K_k = (lambda_k + s) T C_k) at s = i omega,
    nu_sigma_f multiplied by factor (see the module docstring)."""
    p, G = m['p'], m['G']
    kept, ck, n = m['kept'], len(m['kept']), m['n']
    s = 1j*omega
    nsf = p['nu_sigma_f']*factor
    prompt = (1.-m['births'])*nsf           # the prompt part of each fissioning group
    chi_p, S = p['chi_prompt'], p['scatter']
    a = np.zeros((n, n), dtype=complex)
    for g in range(G):
        outsc = float(S[:, g].sum()-S[g, g])
        a[2*g, 2*g+1] = 1.0/p['D'][g]
        a[2*g+1, 2*g] = s/p['v'][g]+p['sigma_a'][g]+outsc-chi_p[g]*prompt[g]
        for h in range(G):
            if h != g:
                a[2*g+1, 2*h] = -S[g, h]-chi_p[g]*prompt[h]
        for k, i in enumerate(kept):
            a[2*g+1, 2*G+ck+k] = (-m['chis'][i, g]*m['lambdas'][i]
                                  /((m['lambdas'][i]+s)*m['T']))
    for k, i in enumerate(kept):
        for h in range(G):
            a[2*G+k, 2*h] = m['betas'][i, h]*nsf[h]
    return a


def _transition(m: dict, a: np.ndarray, h: float) -> np.ndarray:
    """expm(a h) with the K rows set to their exact identity rows (the
    exact expm's: K' = 0)."""
    E = la.expm(a*h)
    for c in _cidx(m):
        E[c, :] = 0.
        E[c, c] = 1.
    return E


def _boundary(m: dict, omega: float, nn: int) -> tuple[list, list, list]:
    """Boundary rows (rows, cols, vals) of the node system: the face rows,
    I_k(0) = 0 and the closure K_k(L) - I_k(L) = 0 ((lambda_k + s) T C_k =
    I_k(L))."""
    G, n, ck = m['G'], m['n'], len(m['kept'])
    last = (nn-1)*n
    rows: list = []
    cols: list = []
    vals: list = []
    for g in range(G):
        k0, kL = _face_component(m['bc'], g)
        rows += [g, G+g]
        cols += [k0, last+kL]
        vals += [1., 1.]
    for k, i in enumerate(m['kept']):
        rows += [2*G+k, 2*G+ck+k, 2*G+ck+k]
        cols += [2*G+k, last+2*G+ck+k, last+2*G+k]
        vals += [1., 1., -1.]
    return rows, cols, vals


def _pieces(L: float, x0: float | None = None) -> list[tuple]:
    if x0 is None:
        return [(0., L, None)]
    return [(0., x0, None), (x0, L, None)]


def _system(m: dict, factor: float, omega: float, refine: int = 1,
            x0: float | None = None, rate: float | None = None) -> dict | None:
    """The node system of the state at omega (factor on nu_sigma_f):
    dict(pieces, a, mats, rates, segs, hs, trans, big), or None when
    flowing._ms_layout gives up. x0 splits the slab (a node there); rate
    overrides the layout rate (the propagating solve uses the faster of
    the dynamic and the steady matrix)."""
    pieces = _pieces(m['L'], x0)
    a = _a(m, factor, omega)
    r = _growth_rate(a) if rate is None else rate
    rates = [r]*len(pieces)
    layout = _ms_layout(pieces, rates, refine)
    if layout is None:
        return None
    segs, hs = layout
    trans = [_transition(m, a, h) for h in hs]
    nn = len(segs)+1
    rows, cols, vals = _boundary(m, omega, nn)
    big = _ms_matrix(rows, cols, vals, [trans[q] for q, _ in segs], m['n'], nn)
    return dict(pieces=pieces, a=a, mats=[a]*len(pieces), rates=rates, segs=segs,
                hs=hs, trans=trans, big=big)


def _det_sign(m: dict, factor: float) -> float:
    """Sign of det of the steady node system at factor: -1., +1., 0. when
    SuperLU finds it exactly singular, NaN when the layout gives up or a
    pivot is not finite. det = sign(P_r) sign(P_c) prod(diag U) of
    P_r A P_c = L U (unit L); the steady system is real. The det equals
    det(B0 + B1 E_N...E_1) of the boundary rows applied to the composite
    transition whatever the segment count, so its sign is a function of
    the factor alone."""
    sysm = _system(m, factor, 0.)
    if sysm is None:
        return float('nan')
    try:
        lu = splu(sysm['big'])
    except RuntimeError:            # exactly singular in floating point
        return 0.
    d = np.real(lu.U.diagonal())
    if not np.all(np.isfinite(d)):
        return float('nan')
    if np.any(d == 0.):
        return 0.
    negative = int(np.count_nonzero(d < 0.))
    return ((-1. if negative % 2 else 1.)*_perm_parity(lu.perm_r)
            *_perm_parity(lu.perm_c))


def _steady_nodes(m: dict, factor: float, refine: int = 1,
                  rate: float | None = None) -> dict | None:
    """The steady null state at the nodes (smallest right singular vector
    of the node system by inverse iteration on its LU factors from a fixed
    start; the dense SVD when it is exactly singular and small): the
    _system dict plus y (nodes, n), arbitrary scale; None when the layout
    gives up or the system is exactly singular and too large."""
    sysm = _system(m, factor, 0., refine, rate=rate)
    if sysm is None:
        return None
    big = sysm['big']
    try:
        lu = splu(big)
    except RuntimeError:            # exactly singular in floating point
        if big.shape[0] > _MS_DENSE_MAX:
            return None
        y = la.svd(big.toarray())[2][-1].conj()
    else:
        y = np.ones(big.shape[0], dtype=complex)
        for _ in range(4):
            y = lu.solve(lu.solve(y, trans='H'))
            y = y/np.linalg.norm(y)
    if not np.all(np.isfinite(y)):
        return None
    sysm['y'] = y.reshape(len(sysm['segs'])+1, m['n'])
    return sysm


def _production(m: dict, factor: float, sysm: dict, y: np.ndarray) -> complex:
    """sum_g int nu_sigma_f,g phi_g dx of the node states y (exact segment
    integrals, the augmented matrix [[A_0, 0], [nu_sigma_f row, 0]]), with
    the factor's nu_sigma_f."""
    n, G = m['n'], m['G']
    nsf = m['p']['nu_sigma_f']*factor
    a0 = _a(m, factor, 0.)
    W = np.zeros((n+1, n+1), dtype=complex)
    W[:n, :n] = a0
    for g in range(G):
        W[n, 2*g] = nsf[g]
    ew = [la.expm(W*h) for h in sysm['hs']]
    prod = 0.+0.j
    for j, (q, _) in enumerate(sysm['segs']):
        prod += (ew[q]@np.append(y[j], 0.))[n]
    return prod


def _steady_pair(m: dict, factor: float, cells=None, xs=None) -> dict:
    """Refine-1 steady node state at factor and its estimate against the
    refine-2 solve at the same factor: dict(one, probe, err); err =
    _NULL_EST_FACTOR x the per-group flux-shape discrepancy
    (flowing._shape_discrepancy) stacked over the 401 probe points, the
    cells ((x_left, width) pairs) and the points xs when given; inf when a
    solve fails."""
    flux = _flux(m)
    one = _steady_nodes(m, factor, 1)
    two = _steady_nodes(m, factor, 2)
    out = dict(one=one, probe=None, err=float('inf'))
    if one is None or two is None:
        return out
    probe = _probe_x(m['L'])
    st = _ms_points(one['segs'], one['mats'], one['y'], probe)
    a = [st[:, flux]]
    b = [_ms_points(two['segs'], two['mats'], two['y'], probe)[:, flux]]
    if cells is not None and len(cells):
        a.append(_ms_cells(one['pieces'], one['segs'], one['mats'], one['rates'],
                           one['y'], cells, flux))
        b.append(_ms_cells(two['pieces'], two['segs'], two['mats'], two['rates'],
                           two['y'], cells, flux))
    if xs is not None and len(xs):
        a.append(_ms_points(one['segs'], one['mats'], one['y'], xs)[:, flux])
        b.append(_ms_points(two['segs'], two['mats'], two['y'], xs)[:, flux])
    out.update(probe=st, err=_NULL_EST_FACTOR*_shape_discrepancy(np.vstack(a),
                                                                 np.vstack(b)))
    return out


# ---------------------------------------------------------------------------
# criticality
# ---------------------------------------------------------------------------

def _sign_or_raise(m: dict, f: float) -> float:
    s = _det_sign(m, f)
    if not np.isfinite(s):
        raise ValueError(
            'the sign of the det of the u = infinity steady node system is not '
            f'computable at the nu_sigma_f factor {f:.12g} (a layout over '
            f'{_MS_MAX_SEGS} segments of at most {_MS_GROWTH:g} e-folds, or a '
            'non-finite pivot): refused')
    return s


def _bisect(m: dict, lo: float, hi: float, s_lo: float) -> tuple[float, float]:
    """Bisect a det sign change on [lo, hi] (sign s_lo at lo) to
    hi - lo < _MS_ROOT_RTOL*hi; (mid, mid) when the det vanishes there."""
    for _ in range(200):
        if hi-lo < _MS_ROOT_RTOL*hi:
            break
        mid = 0.5*(lo+hi)
        s = _sign_or_raise(m, mid)
        if s == 0.:
            return mid, mid
        if s == s_lo:
            lo = mid
        else:
            hi = mid
    return lo, hi


def _scan(m: dict) -> float:
    """The fundamental's nu_sigma_f factor (see the module docstring)."""
    G, bc = m['G'], m['bc']
    grid = np.linspace(*_GRID)
    skipped: list = []

    def found() -> str:
        if not skipped:
            return ''
        return (f'; {len(skipped)} root(s) at nu_sigma_f factors {min(skipped):.10g}'
                f' .. {max(skipped):.10g} have a determined steady state that is '
                'not positive in every group beyond its estimated error (higher '
                'spatial or energy modes)')

    def judge(lo: float, hi: float) -> float | None:
        f = lo if lo == hi else 0.5*(lo+hi)
        pair = _steady_pair(m, f)
        if not pair['err'] <= _NULL_TOL:
            raise ValueError(
                'no positive-fundamental criticality root: the root at the '
                f'nu_sigma_f factor {f:.12g} has a numerically undetermined steady '
                f'state, estimated flux-shape error {_estimate_text(pair["err"])} '
                f'(each group relative to its own maximum, worst group; '
                f'{_NULL_EST_FACTOR:g} x the difference of the solves with the '
                'segment layout and with every segment halved, at the 401 probe '
                f'points) above {_NULL_TOL:.0e}; it can be the fundamental, so no '
                f'root above it is returned (L = {m["L"]:g} cm)'+found())
        if _ms_positive(pair['probe'], pair['err'], G, bc):
            return f
        skipped.append(f)
        return None

    s_prev = _sign_or_raise(m, float(grid[0]))
    if s_prev == 0.:
        f = judge(float(grid[0]), float(grid[0]))
        if f is not None:
            return f
    for i in range(1, len(grid)):
        lo, hi = float(grid[i-1]), float(grid[i])
        s_hi = _sign_or_raise(m, hi)
        br = None
        if s_hi == 0.:                  # a root on the grid factor itself
            br = (hi, hi)
        elif s_prev != 0. and s_hi != s_prev:
            br = _bisect(m, lo, hi, s_prev)
        if br is not None:
            f = judge(*br)
            if f is not None:
                return f
        s_prev = s_hi
    raise ValueError(
        f'no positive-fundamental criticality root for nu_sigma_f factors in '
        f'[{_GRID[0]:g}, {_GRID[1]:g}] (the u = infinity det walked upward)'
        + (found() if skipped else '; no sign change of the det: give a medium '
           'nu_sigma_f within a factor 4 of the critical one'))


def _require_critical(m: dict, s: float) -> None:
    """A supplied factor must show a det sign change (or zero) across
    s (1 -+ _CRIT_RTOL)."""
    signs = [_det_sign(m, s*f) for f in (1.-_CRIT_RTOL, 1.+_CRIT_RTOL)]
    if not all(np.isfinite(v) for v in signs):
        raise ValueError(_undetermined_message(float('inf'), m['L']))
    if _brackets(signs[0], signs[1]):
        return
    raise ValueError(
        f'nu_sigma_f_factor = {s!r} is not critical: the det of the u = infinity '
        'steady node system has no sign change for nu_sigma_f_factor*(1 +- '
        f'{_CRIT_RTOL:.0e}); omit nu_sigma_f_factor or pass a critical_nu_sigma_f '
        'factor')


def _undetermined_message(err: float, L: float) -> str:
    return ('the u = infinity steady state is numerically undetermined: its '
            f'estimated flux-shape error {_estimate_text(err)} (each group relative '
            f'to its own maximum, worst group; {_NULL_EST_FACTOR:g} x the difference '
            'of the solves with the segment layout and with every segment halved, '
            'at the probe points, the sampled cells and any requested points) '
            f'exceeds {_NULL_TOL:.0e} (L = {L:g} cm)')


def _not_positive_message(supplied: bool) -> str:
    rule = ('positive beyond its estimated error (in every group the interior flux '
            "above the estimate times the group's own maximum, and the outward "
            'slope on a zero_flux face)')
    if supplied:
        return ('the u = infinity steady state at the supplied nu_sigma_f_factor is '
                f'not {rule}: a higher spatial or energy mode may be critical there; '
                'omit nu_sigma_f_factor to scan for the fundamental')
    return f'the u = infinity steady state at the scan root is not {rule}'


def _critical_state(m: dict, factor, cells=None, xs=None) -> tuple[float, dict]:
    """The steady gates of the references: the scan (factor None) or a
    supplied, critical factor; the refine-1 state and its estimate over the
    probe points, the cells and the points xs; determinacy, then
    positivity. Returns (factor, pair)."""
    _require_fission(m)
    supplied = factor is not None
    if supplied:
        s = _factor_arg(factor)
        _require_critical(m, s)
    else:
        s = _scan(m)
    pair = _steady_pair(m, s, cells=cells, xs=xs)
    if not pair['err'] <= _NULL_TOL:
        raise ValueError(_undetermined_message(pair['err'], m['L']))
    if not _ms_positive(pair['probe'], pair['err'], m['G'], m['bc']):
        raise ValueError(_not_positive_message(supplied))
    return s, pair


def critical_nu_sigma_f(medium: dict, precursors: list[dict], length: float,
                        loop_length: float | None, *, left: str,
                        right: str) -> float | tuple[float, np.ndarray]:
    """nu_sigma_f for which the u = infinity slab is critical at the given
    sigma_a, for the fundamental mode: every group's nu_sigma_f is
    multiplied by one common factor s, found by walking the factors
    np.linspace(0.25, 4, 1501) upward on the sign of the det of the steady
    multiple-shooting system, bisecting each sign change (or exact zero) to
    a relative 1e-13 and judging the root on its null state (refine 1 vs
    refine 2 at the 401 probe points, 1.25 x per group, undetermined above
    1e-3; positive in every group beyond that estimate, the outward slope
    on a zero_flux face): the first determined positive root is returned;
    determined non-positive roots are skipped; an undetermined root met
    first, no positive root, or no sign change (the medium's nu_sigma_f not
    within a factor 4 of critical) raises ValueError. See the module
    docstring for the model.

    medium: as flowing (D, v, sigma_a, nu_sigma_f, scatter, chi_prompt; its
    u is validated but not used); precursors: as flowing (beta per group,
    chi, lambda); length L (cm); loop_length: the external loop (cm,
    finite, >= 0; the circuit is T = L + loop_length) or None for an open
    inlet (no recirculation: C = 0, the slab is prompt critical); faces
    left / right: 'reflecting' or 'zero_flux' (required).

    Returns flowing.critical_nu_sigma_f's convention: the critical
    nu_sigma_f (a float) for one group, else (s, the per-group
    nu_sigma_f*s)."""
    with _named('critical_nu_sigma_f'):
        m = _model(medium, precursors, length, loop_length, left, right)
        _require_fission(m)
        s = _scan(m)
        nsf = m['p']['nu_sigma_f']*s
        return float(nsf[0]) if m['G'] == 1 else (float(s), nsf)


def _shape_out(arr: np.ndarray, G: int):
    """(G, ...) array, 1-D for one group (flowing's convention)."""
    return arr[0] if G == 1 else arr


def static_reference_cell_averages(medium: dict, precursors: list[dict],
                                   length: float, loop_length: float | None,
                                   mesh: Mesh1D, *, nu_sigma_f_factor=None,
                                   left: str, right: str, x=None) -> dict:
    """The critical u = infinity steady state: exact cell averages over
    mesh, normalized to unit fission production (sum_g int nu_sigma_f,g
    phi0_g dx = 1, with the critical nu_sigma_f).

    nu_sigma_f_factor None: the factor of critical_nu_sigma_f (its scan);
    else a supplied factor, which must show a det sign change (or zero)
    across nu_sigma_f_factor*(1 -+ 1e-5), else ValueError. The state is the
    refine-1 multiple-shooting null state at the factor; error_estimate is
    1.25 x the per-group flux-shape difference from the solve with every
    segment halved (at the same factor) over the 401 probe points, the
    sampled cells (about 10 cm apart, first and last) and the points x;
    above 1e-3: ValueError (undetermined); the state must be positive beyond
    that estimate in every group (outward slope on a zero_flux face), else
    ValueError. Inputs as critical_nu_sigma_f; mesh: a Mesh1D of length L;
    x: points in [0, L] or None.

    Returns dict: nu_sigma_f_factor (s), nu_sigma_f (the critical
    nu_sigma_f: a float for one group, else the (G,) array), phi0 (cell
    averages, (G, n), 1-D for one group), C0 ((C,): each family's uniform
    precursor density; exactly 0 for an open inlet and for a family with
    beta = 0), phi_x, J_x ((G, nx), 1-D for one group) and C_x ((C, nx))
    at x (None without x), error_estimate. All real."""
    name = 'static_reference_cell_averages'
    with _named(name):
        m = _model(medium, precursors, length, loop_length, left, right)
        mesh = _mesh_arg(mesh, m['L'])
        xs = None if x is None else _points_arg(x, m['L'])
        G, C = m['G'], m['C']
        left_e = mesh.cell_centers-mesh.cell_widths/2
        cells = [(left_e[i], mesh.cell_widths[i]) for i in range(mesh.n_cells)]
        s, pair = _critical_state(m, nu_sigma_f_factor,
                                  cells=[cells[i] for i in _sampled_cells(mesh)],
                                  xs=xs)
        one = pair['one']
        prod = _production(m, s, one, one['y'])
        if not (np.isfinite(prod) and prod != 0):
            raise ValueError('degenerate steady state; cannot normalize')
        y = one['y']/prod
        av = _ms_cells(one['pieces'], one['segs'], one['mats'], one['rates'], y,
                       cells, _flux(m))
        c0 = np.zeros(C)
        for k, (i, f) in enumerate(zip(m['kept'], _c_scale(m, 0.))):
            c0[i] = float(np.real(y[0, _cidx(m)[k]]*f))
        nsf = m['p']['nu_sigma_f']*s
        out = dict(nu_sigma_f_factor=float(s),
                   nu_sigma_f=(float(nsf[0]) if G == 1 else nsf),
                   phi0=_shape_out(np.real(av.T), G), C0=c0, phi_x=None, J_x=None,
                   C_x=None, error_estimate=float(pair['err']))
        if xs is not None:
            pts = _ms_points(one['segs'], one['mats'], y, xs)
            ptr = np.real(pts)
            cx = np.zeros((C, xs.size))
            for k, (i, f) in enumerate(zip(m['kept'], _c_scale(m, 0.))):
                cx[i] = np.real(pts[:, _cidx(m)[k]]*f)
            out.update(phi_x=_shape_out(ptr[:, _flux(m)].T, G),
                       J_x=_shape_out(ptr[:, [2*g+1 for g in range(G)]].T, G),
                       C_x=cx)
        return out


# ---------------------------------------------------------------------------
# near-critical low-frequency guard (TASK-20261023-01 P2)
# ---------------------------------------------------------------------------

def _fission_sensitivity(base: np.ndarray, perturbed: np.ndarray,
                         h: float) -> float:
    """S = D(base', base)/h of the near-critical guard (see the comment above
    _LOWW_C): the per-column max |perturbed - base| / max |base|, worst
    column, inf when a value is not finite (the perturbed solve failed or
    gave a non-finite value) or a column vanishes in the base alone. The
    metric is flowing._component_discrepancy's, reimplemented here on
    purpose: the VM4b/VM10 spies on the module attribute
    uinf._component_discrepancy must see only the estimate's one call."""
    if not (np.all(np.isfinite(base)) and np.all(np.isfinite(perturbed))):
        return float('inf')
    worst = 0.
    for c in range(base.shape[1]):
        num = float(np.abs(perturbed[:, c]-base[:, c]).max())
        den = float(np.abs(base[:, c]).max())
        if den == 0.:
            if num != 0.:
                return float('inf')
            continue
        worst = max(worst, num/den)
    return worst/h


def _loww_guard(kind: str, omega: float, S: float, err: float) -> None:
    """ValueError when the dynamic response is too close to criticality to be
    resolved in double precision: _LOWW_C eps S > _LOWW_TOL (exactly equal
    accepted), or S not finite (see the comment above _LOWW_C). `kind` is
    'point-source response' or 'propagating-forcing response'; `err` is the
    estimate the message names; the uinf.<function>: prefix comes from
    _named."""
    e = _LOWW_C*np.finfo(float).eps*S
    if np.isfinite(S) and not e > _LOWW_TOL:
        return
    raise ValueError(
        f'the {kind} at omega = {omega:g} rad/s is too close to criticality to '
        'be resolved in double precision: its sensitivity to the fission rate '
        f'is S = {S:.3e} (each component\'s change relative to its own maximum '
        'when nu_sigma_f is scaled by 1 + 2^-32, divided by 2^-32), so the '
        'rounding of the coefficients and of the solve can move it by up to '
        f'{_LOWW_C:g} x eps x S = {e:.2e}, above {_LOWW_TOL:.0e}, which the '
        f'segment-halving estimate ({_estimate_text(err)}) does not see; raise '
        'omega or move the medium away from criticality: refused')


# ---------------------------------------------------------------------------
# point sources and Green's functions
# ---------------------------------------------------------------------------

def _source_solve(m: dict, omega: float, x0: float, group: int, strength: complex,
                  refine: int, *, factor: float = 1.,
                  rate: float | None = None) -> dict:
    """The node states of the point-source problem: the jump
    [J_group] = -strength on the node at x0 (the transition into it).
    factor scales nu_sigma_f and rate overrides the layout rate, both for
    the near-critical guard's perturbed solve; the defaults are the call's
    own values (factor 1, the layout's own rate; bitwise unchanged)."""
    sysm = _system(m, factor, omega, refine, x0=x0, rate=rate)
    if sysm is None:
        raise ValueError(f'the medium is too stiff for the multiple-shooting layout '
                         f'(over {_MS_MAX_SEGS} segments)')
    n, segs = m['n'], sysm['segs']
    nn = len(segs)+1
    j0 = next(j for j, (q, xn) in enumerate(segs) if q == 1 and xn == x0)
    rhs = np.zeros(n*nn, dtype=complex)
    rhs[n*j0+2*group+1] = -strength         # y_j0 - E y_(j0-1) = jump (x0+)
    try:
        y = splu(sysm['big']).solve(rhs).reshape(nn, n)
    except RuntimeError:                    # exactly singular in floating point
        raise ValueError(f'the source problem is singular at omega = {omega:g} (a '
                         'critical system at omega = 0?)') from None
    if not np.all(np.isfinite(y)):
        raise ValueError(f'the source problem has no finite solution at omega = '
                         f'{omega:g}')
    sysm['y'] = y
    return sysm


def _point_source(name: str, medium: dict, precursors: list[dict], length,
                  loop_length, x, x0, omega, group, left: str, right: str,
                  strength, family) -> dict:
    if family is not None:
        raise ValueError('precursor-row sources (family=) are not defined on the u = '
                         'infinity path: give a neutron source group (group=)')
    m = _model(medium, precursors, length, loop_length, left, right)
    G, C = m['G'], m['C']
    _, j = _source_kind(G, C, group, None)
    omega = float(omega)
    if not np.isfinite(omega):
        raise ValueError(f'omega = {omega!r} must be finite')
    x0 = float(x0)
    if not (np.isfinite(x0) and 0. < x0 < m['L']):
        raise ValueError(f'x0 = {x0!r} must lie inside the slab, 0 < x0 < {m["L"]:g}')
    xs = _points_arg(x, m['L'])
    q = complex(strength)
    if not np.isfinite(q):
        raise ValueError('strength must be finite')
    one = _source_solve(m, omega, x0, j, q, 1)
    two = _source_solve(m, omega, x0, j, q, 2)
    comps = [c for g in range(G) for c in (2*g, 2*g+1)]+_cidx(m)
    probe = _probe_x(m['L'])
    sets = np.concatenate([probe, xs])
    a = _ms_points(one['segs'], one['mats'], one['y'], sets)
    b = _ms_points(two['segs'], two['mats'], two['y'], sets)
    err = _NULL_EST_FACTOR*_component_discrepancy(a[:, comps], b[:, comps])
    if not err <= _NULL_TOL:
        raise ValueError(
            f'the point-source response at omega = {omega:g} rad/s is numerically '
            f'undetermined: its estimated error {_estimate_text(err)} (each flux, '
            'current and precursor component relative to its own maximum, worst '
            f'component; {_NULL_EST_FACTOR:g} x its difference from the same solve '
            'with every segment halved, at the 401 probe points and the points x) '
            f'exceeds {_NULL_TOL:.0e}')
    try:
        pert = _source_solve(m, omega, x0, j, q, 1, factor=1.+_LOWW_H,
                             rate=one['rates'][0])
    except ValueError:                 # the perturbed source problem failed
        S = float('inf')
    else:                              # only the solve is guarded
        pert_pts = _ms_points(pert['segs'], pert['mats'], pert['y'], sets)
        S = _fission_sensitivity(a[:, comps], pert_pts[:, comps], _LOWW_H)
    _loww_guard('point-source response', omega, S, err)
    pts = a[probe.size:]
    cx = np.zeros((C, xs.size), dtype=complex)
    for k, (i, f) in enumerate(zip(m['kept'], _c_scale(m, omega))):
        cx[i] = pts[:, _cidx(m)[k]]*f
    return dict(phi=_shape_out(pts[:, _flux(m)].T, G),
                J=_shape_out(pts[:, [2*g+1 for g in range(G)]].T, G), C=cx,
                error_estimate=float(err), _m=m)


def point_source_response(medium: dict, precursors: list[dict], length: float,
                          loop_length: float | None, x, x0: float, omega: float, *,
                          group: int, left: str, right: str,
                          strength: complex = 1.0, family=None) -> dict:
    """Exact u = infinity response, at the points x, to a neutron point
    source of `strength` (+ strength delta(x - x0), a unit source density
    integrated over x) in group `group` at 0 < x0 < L, at omega (any
    criticality: a source problem with the medium's sigma_a and nu_sigma_f
    as given). The state jumps at x0 by [J_group] = -strength (J = +D phi')
    and is otherwise propagated exactly by multiple shooting (x0 a node);
    at x0 itself the returned value is the downstream one. A precursor-row
    source (family=...) raises ValueError: the u = infinity precursors are
    uniform over the circuit.

    error_estimate: 1.25 x the largest difference, per component (each
    group's phi and J, each family's C, relative to that component's
    maximum, worst component), from the same solve with every segment
    halved, at the 401 probe points and the points x; above 1e-3:
    ValueError (undetermined; new relative to flowing). ValueError also for
    x0 outside (0, L), a non-finite omega, a singular source problem (a
    critical medium at omega = 0) or a layout over 20000 segments, and,
    after the estimate (so after its refusal), for a response too close to
    criticality to be resolved at low frequency: 100 eps S > 1e-6 (S the
    response's sensitivity to nu_sigma_f scaled by 1 + 2**-32; see the
    module docstring).

    Returns {'phi': (G, nx) (1-D for one group), 'J': as phi, 'C': (C, nx)
    (uniform in x; exactly 0 for an open inlet), 'error_estimate'}."""
    name = 'point_source_response'
    with _named(name):
        r = _point_source(name, medium, precursors, length, loop_length, x, x0,
                          omega, group, left, right, strength, family)
        r.pop('_m')
        return r


def green_function(medium: dict, precursors: list[dict], length: float,
                   loop_length: float | None, x, x0: float, omega: float, *,
                   form: str, group: int, left: str, right: str) -> dict:
    """Exact u = infinity Green's function at the points x for a unit
    neutron point source in group `group` at x0 (point_source_response),
    by the rules of flowing.green_function: form='D' (the equation
    multiplied by D, L G = I delta): G_D = -response; form='grad2' (each
    neutron row divided by its D): the source column multiplied by D_group,
    G_grad2 = -D_group response. form has no default. Returns {'phi':
    (G, nx) (1-D for one group), 'C': (C, nx), 'error_estimate'} (the
    response's estimate). The response also carries point_source_response's
    near-critical low-frequency refusal (see its docstring and the module
    docstring)."""
    name = 'green_function'
    with _named(name):
        _green_form(form)
        r = _point_source(name, medium, precursors, length, loop_length, x, x0,
                          omega, group, left, right, 1.0, None)
        f = -1.0
        if form == 'grad2':
            f = -float(r['_m']['p']['D'][int(group)])
        return dict(phi=np.asarray(r['phi'])*f, C=np.asarray(r['C'])*f,
                    error_estimate=r['error_estimate'])


# ---------------------------------------------------------------------------
# propagating perturbation (fuel-carried forcing exp(-i k x))
# ---------------------------------------------------------------------------

def _forcing_arg(forcing, G: int) -> tuple[np.ndarray, np.ndarray]:
    """(dSigma_a (G,), dnu_sigma_f (G,)), absolute amplitudes (1/cm); keys
    among UINF_FORCING, each a real scalar (every group) or one value per
    group; 'u' refused (velocity forcing is undefined at infinite speed)."""
    if not isinstance(forcing, dict) or not forcing:
        raise ValueError(f'forcing must be a non-empty dict with keys among '
                         f'{UINF_FORCING} (absolute amplitudes)')
    if 'u' in forcing:
        raise ValueError("forcing key 'u': velocity forcing is undefined at infinite "
                         'fuel speed (the u = infinity path has no u); keys: '
                         f'{UINF_FORCING}')
    unknown = sorted(str(k) for k in set(forcing)-set(UINF_FORCING))
    if unknown:
        raise ValueError(f'unknown forcing key(s) {unknown}; known: {UINF_FORCING}')

    def per_group(key: str) -> np.ndarray:
        raw = forcing.get(key, 0.)
        if np.iscomplexobj(raw):
            raise ValueError(f'forcing {key} must be real (an absolute amplitude, 1/cm)')
        v = np.asarray(raw, dtype=float)
        if v.ndim == 0:
            v = np.full(G, float(v))
        elif v.shape != (G,):
            raise ValueError(f'forcing {key}: a scalar or one value per group (G = {G})')
        if not np.all(np.isfinite(v)):
            raise ValueError(f'forcing {key} must be finite')
        return v
    dsa, dnsf = per_group('sigma_a'), per_group('nu_sigma_f')
    if not (np.any(dsa != 0) or np.any(dnsf != 0)):
        raise ValueError('forcing: every amplitude is zero')
    return dsa, dnsf


def _forcing_block(m: dict, dsa: np.ndarray, dnsf: np.ndarray) -> np.ndarray:
    """The block B forced by the modulated steady state w = exp(-i k x) z_s:
    J_g rows + dSigma_a,g phi0_g - chi_prompt,g sum_h (1 - beta_h)
    dnu_sigma_f,h phi0_h; I_k rows + sum_h beta_kh dnu_sigma_f,h phi0_h."""
    G, n, chi_p = m['G'], m['n'], m['p']['chi_prompt']
    prompt = (1.-m['births'])*dnsf
    B = np.zeros((n, n), dtype=complex)
    for g in range(G):
        B[2*g+1, 2*g] += dsa[g]
        for h in range(G):
            B[2*g+1, 2*h] += -chi_p[g]*prompt[h]
    for k, i in enumerate(m['kept']):
        for h in range(G):
            B[2*G+k, 2*h] = m['betas'][i, h]*dnsf[h]
    return B


def _propagating_solve(m: dict, s: float, omega: float, k: float,
                       amps: tuple, refine: int) -> dict:
    """The steady null state at the nodes (the layout of the faster of
    A_omega and A_0), normalized to unit fission production and modulated,
    w_j = exp(-i k x_j) z_s(x_j), and the dynamic node states from
    y_{j+1} = E11 y_j + E12 w_j, E = expm([[A_omega, B], [0, A_0 - i k I]] h),
    under the dynamic boundary rows; returns dict(pieces, segs, mats,
    rates, nodes (nodes, 2n): [y, w])."""
    n = m['n']
    a_w, a_0 = _a(m, s, omega), _a(m, s, 0.)
    rate = max(_growth_rate(a_w), _growth_rate(a_0))
    st = _steady_nodes(m, s, refine, rate=rate)
    if st is None:
        raise ValueError(f'no multiple-shooting steady solution (a medium too stiff '
                         f'for the layout, over {_MS_MAX_SEGS} segments)')
    prod = _production(m, s, st, st['y'])
    if not (np.isfinite(prod) and prod != 0):
        raise ValueError('degenerate steady state; cannot normalize')
    segs, hs = st['segs'], st['hs']
    xn = np.array([sg[1] for sg in segs]+[m['L']])
    w = (st['y']/prod)*np.exp(-1j*k*xn)[:, None]
    P = np.zeros((2*n, 2*n), dtype=complex)
    P[:n, :n] = a_w
    P[:n, n:] = _forcing_block(m, *amps)
    P[n:, n:] = a_0-1j*k*np.eye(n)
    e11, e12 = [], []
    for h in hs:
        E = la.expm(P*h)
        E11, E12 = E[:n, :n].copy(), E[:n, n:].copy()
        for c in _cidx(m):
            E11[c, :] = 0.
            E11[c, c] = 1.
            E12[c, :] = 0.
        e11.append(E11)
        e12.append(E12)
    nn = len(segs)+1
    rows, cols, vals = _boundary(m, omega, nn)
    big = _ms_matrix(rows, cols, vals, [e11[q] for q, _ in segs], n, nn)
    rhs = np.zeros(n*nn, dtype=complex)
    for j, (q, _) in enumerate(segs):
        rhs[n*(j+1):n*(j+2)] = e12[q]@w[j]
    try:
        y = splu(big).solve(rhs).reshape(nn, n)
    except RuntimeError:            # exactly singular in floating point
        raise ValueError(f'the dynamic system is singular at omega = {omega:g}') from None
    if not np.all(np.isfinite(y)):
        raise ValueError(f'the dynamic system has no finite solution at omega = '
                         f'{omega:g}')
    return dict(pieces=st['pieces'], segs=segs, mats=[P]*len(st['pieces']),
                rates=st['rates'], nodes=np.hstack([y, w]))


def _propagating_perturbed(m: dict, s: float, omega: float, k: float,
                           amps: tuple, sol: dict) -> dict | None:
    """The refine-1 dynamic solve with only the dynamic block A_omega scaled:
    A_omega at s (1 + h) for the near-critical guard (h = _LOWW_H), with the
    steady state w, the forcing block B, the A_0 - i k I block and the layout
    rate of the refine-1 solve `sol` unchanged (its segments and step sizes
    are reused, so the segment layout does not move). None when the layout
    gives up or the solve is singular or non-finite; the caller then has
    S = inf."""
    n = m['n']
    layout = _ms_layout(sol['pieces'], sol['rates'], 1)
    if layout is None:
        return None
    segs, hs = layout
    w = sol['nodes'][:, n:]
    P = np.zeros((2*n, 2*n), dtype=complex)
    P[:n, :n] = _a(m, s*(1.+_LOWW_H), omega)
    P[:n, n:] = _forcing_block(m, *amps)
    P[n:, n:] = _a(m, s, 0.)-1j*k*np.eye(n)
    e11, e12 = [], []
    for h in hs:
        E = la.expm(P*h)
        E11, E12 = E[:n, :n].copy(), E[:n, n:].copy()
        for c in _cidx(m):
            E11[c, :] = 0.
            E11[c, c] = 1.
            E12[c, :] = 0.
        e11.append(E11)
        e12.append(E12)
    nn = len(segs)+1
    rows, cols, vals = _boundary(m, omega, nn)
    big = _ms_matrix(rows, cols, vals, [e11[q] for q, _ in segs], n, nn)
    rhs = np.zeros(n*nn, dtype=complex)
    for j, (q, _) in enumerate(segs):
        rhs[n*(j+1):n*(j+2)] = e12[q]@w[j]
    try:
        y = splu(big).solve(rhs).reshape(nn, n)
    except RuntimeError:            # exactly singular in floating point
        return None
    if not np.all(np.isfinite(y)):
        return None
    return dict(pieces=sol['pieces'], segs=segs, mats=[P]*len(sol['pieces']),
                rates=sol['rates'], nodes=np.hstack([y, w]))


def propagating_reference_cell_averages(medium: dict, precursors: list[dict],
                                        mesh: Mesh1D, omega: float,
                                        loop_length: float | None, forcing: dict, *,
                                        k: float, x=None, nu_sigma_f_factor=None,
                                        left: str, right: str) -> dict:
    """Exact u = infinity response to a propagating perturbation
    dX exp(-i k x) (phase origin at the inlet face x = 0) about the critical
    steady state, at omega != 0: forcing = {'sigma_a': dSigma_a,
    'nu_sigma_f': dnu_sigma_f} (absolute amplitudes, 1/cm; a scalar for
    every group or one value per group), carried exactly by the block
    [[A_omega, B], [0, A_0 - i k I]] on the modulated steady state
    w = exp(-i k x) z_s (flowing's propagating construction): the J_g rows
    get + dSigma_a,g phi0_g - chi_prompt,g sum_h (1 - beta_h)
    dnu_sigma_f,h phi0_h, the I rows + sum_h beta_ih dnu_sigma_f,h phi0_h.
    k (rad/cm) is required and finite: at infinite speed omega/u is 0, so
    the perturbation's own speed u_p must be given (k = omega/u_p); k = 0
    is an in-phase uniform perturbation. A forcing key 'u' raises
    ValueError (velocity forcing is undefined at infinite speed).

    Steady state: as static_reference_cell_averages (the scan, or a
    supplied critical nu_sigma_f_factor; determined and positive, its
    estimate over the probe points and the sampled cells), normalized to
    unit fission production. error_estimate: 1.25 x the largest
    difference per component (each group's flux, each family's C, relative
    to its own maximum, worst component) from the same steady-plus-dynamic
    solve with every segment halved, at the sampled cells and the points
    x; above 1e-3: ValueError (undetermined). ValueError also for omega 0
    or not finite, k None or not finite, an invalid forcing and points
    outside [0, L], and, after the estimate (so after its refusal), for a
    response too close to criticality to be resolved at low frequency:
    100 eps S > 1e-6 (S the response's sensitivity to the dynamic block's
    nu_sigma_f scaled by 1 + 2**-32, the steady state and the layout
    unchanged; see the module docstring). Inputs otherwise as
    critical_nu_sigma_f (the slab is mesh.length long).

    Returns dict: phi (cell averages, (G, n), 1-D for one group), C ((C,),
    each family's uniform value; exactly 0 for an open inlet), phi_x
    ((G, nx), 1-D for one group) and C_x ((C, nx)) at x (None without x),
    k, nu_sigma_f_factor, error_estimate. Complex."""
    name = 'propagating_reference_cell_averages'
    with _named(name):
        omega = float(omega)
        if not np.isfinite(omega) or omega == 0.:
            raise ValueError('omega must be finite and nonzero: a critical system has '
                             'no harmonic response at omega = 0')
        if k is None:
            raise ValueError('k (rad/cm) is required: at infinite fuel speed omega/u '
                             'is 0, so give the perturbation wave number, e.g. '
                             'k = omega/u_p for a perturbation moving at u_p')
        if isinstance(k, bool) or np.iscomplexobj(k):
            raise ValueError('k must be a finite real wave number (rad/cm)')
        k = float(k)
        if not np.isfinite(k):
            raise ValueError('k must be finite (rad/cm)')
        if not isinstance(mesh, Mesh1D):
            raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
        m = _model(medium, precursors, mesh.length, loop_length, left, right)
        G, C = m['G'], m['C']
        amps = _forcing_arg(forcing, G)
        xs = None if x is None else _points_arg(x, m['L'])
        left_e = mesh.cell_centers-mesh.cell_widths/2
        cells = [(left_e[i], mesh.cell_widths[i]) for i in range(mesh.n_cells)]
        idx = _sampled_cells(mesh)
        s, _ = _critical_state(m, nu_sigma_f_factor, cells=[cells[i] for i in idx])
        comps = _flux(m)+_cidx(m)
        sol = _propagating_solve(m, s, omega, k, amps, 1)
        av = _ms_cells(sol['pieces'], sol['segs'], sol['mats'], sol['rates'],
                       sol['nodes'], cells, comps)
        chk = _propagating_solve(m, s, omega, k, amps, 2)
        av2 = _ms_cells(chk['pieces'], chk['segs'], chk['mats'], chk['rates'],
                        chk['nodes'], [cells[i] for i in idx], comps)
        a_set, b_set = av[idx], av2
        pts = None
        if xs is not None:
            pts = _ms_points(sol['segs'], sol['mats'], sol['nodes'], xs)[:, comps]
            pts2 = _ms_points(chk['segs'], chk['mats'], chk['nodes'], xs)[:, comps]
            a_set, b_set = np.vstack([a_set, pts]), np.vstack([b_set, pts2])
        err = _NULL_EST_FACTOR*_component_discrepancy(a_set, b_set)
        if not err <= _NULL_TOL:
            raise ValueError(
                f'the propagating-forcing response at omega = {omega:g} rad/s is '
                f'numerically undetermined: its estimated error {_estimate_text(err)} '
                '(each flux group and precursor family relative to its own maximum, '
                f'worst component; {_NULL_EST_FACTOR:g} x its difference from the '
                'same solve with every segment halved) exceeds '
                f'{_NULL_TOL:.0e}')
        pert = _propagating_perturbed(m, s, omega, k, amps, sol)
        if pert is None:
            S = float('inf')
        else:
            # the sampled cells only: _ms_cells integrates each cell on its
            # own, so these rows are bitwise its all-cell result's rows idx
            p_set = _ms_cells(pert['pieces'], pert['segs'], pert['mats'],
                              pert['rates'], pert['nodes'],
                              [cells[i] for i in idx], comps)
            if xs is not None:
                ptsp = _ms_points(pert['segs'], pert['mats'], pert['nodes'],
                                  xs)[:, comps]
                p_set = np.vstack([p_set, ptsp])
            S = _fission_sensitivity(a_set, p_set, _LOWW_H)
        _loww_guard('propagating-forcing response', omega, S, err)
        c_av = np.zeros(C, dtype=complex)
        y0 = sol['nodes'][0]
        cs = _c_scale(m, omega)
        for kk, i in enumerate(m['kept']):
            c_av[i] = y0[_cidx(m)[kk]]*cs[kk]
        out = dict(phi=_shape_out(av[:, :G].T, G), C=c_av, phi_x=None, C_x=None,
                   k=k, nu_sigma_f_factor=float(s), error_estimate=float(err))
        if pts is not None:
            cx = np.zeros((C, xs.size), dtype=complex)
            for kk, i in enumerate(m['kept']):
                cx[i] = pts[:, G+kk]*cs[kk]
            out.update(phi_x=_shape_out(pts[:, :G].T, G), C_x=cx)
        return out
