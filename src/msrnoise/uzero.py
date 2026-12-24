"""Exact static fuel (u = 0) for the slab noise equations.

The finite-speed path :mod:`msrnoise.flowing` carries precursors by
upwind transport. Its finite-volume rows,
(lambda_i + i omega + u/dx) C_k - (u/dx) C_(k-1), are regular as
u -> 0, where the transport term vanishes; ``flowing.coupled_block``
refuses u = 0 itself by a guard, for every group count. Its expm and
multiple-shooting references solve the ODE form
dC_i/dx = (sum_h beta_ih nu_sigma_f,h phi_h - (lambda_i + i omega) C_i)/u,
which is singular at u = 0, so their limit u -> 0 needs extrapolation.
This module solves u = 0 itself. A nonzero ``medium['u']`` raises
ValueError and names ``flowing``. There is no loop: a ``loop_time_s``
that is not None raises ValueError and names ``flowing``.

Precursors are local. With s = i omega (convention exp(+i omega t)),

    (lambda_i + s) C_i - sum_h beta_ih nu_sigma_f,h phi_h = source_c,i.

The neutron balance is :func:`msrnoise.flowing._neutron_block`: prompt
fission chi_prompt,g * (1 - beta_h) nu_sigma_f,h, and the delayed source
lambda_i chi_ig C_i on the neutron row. Eliminating C gives the delayed
fission

    F_d(omega)_gh = sum_i chi_ig beta_ih nu_sigma_f,h
                    lambda_i / (lambda_i + i omega),

born with each family's delayed spectrum chi_i, not with chi_prompt.

``coupled_block`` / ``solve_coupled`` are the finite-volume block: the
neutron block plus one algebraic precursor row per family per cell.
``source_n`` follows :func:`msrnoise.flowing._source_layout`. Faces are
the finite-volume set (reflecting, vacuum, robin, zero_flux).

``point_source_response`` / ``green_function`` are the uniform-medium
multiple-shooting reference in the state (phi_g, J_g), J = +D phi'.
The jump at the source is [J_group] = -strength. Faces are reflecting
or zero_flux only; vacuum and robin raise ValueError. A precursor-row
source (``family``) raises ValueError. The returned precursor density is

    C_i = sum_h beta_ih nu_sigma_f,h phi_h / (lambda_i + i omega).

Segments are :func:`msrnoise.flowing._ms_layout`. The estimate is
:data:`msrnoise.flowing._NULL_EST_FACTOR` (1.25) times the discrepancy
of each flux, current and precursor component from the same solve with
every segment halved, and a value above
:data:`msrnoise.flowing._NULL_TOL` (1e-3) raises ValueError.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import splu, spsolve

from .mesh import Mesh1D
from .operators import check_precursors
from .flowing import (_MS_MAX_SEGS, _NULL_EST_FACTOR, _NULL_TOL,
                      _component_discrepancy, _estimate_text, _expm_bc,
                      _face_component, _fill_source_n, _green_form,
                      _group_arrays, _growth_rate, _ms_layout, _ms_matrix,
                      _ms_points, _neutron_block, _precursor_arrays,
                      _precursor_source_entries, _probe_x, _source_kind)

__all__ = ['coupled_block', 'solve_coupled', 'point_source_response',
           'green_function']


@contextmanager
def _named(name: str):
    """Every ValueError raised inside names the public function."""
    try:
        yield
    except ValueError as e:
        msg = str(e)
        if msg.startswith('uzero.'):
            raise
        raise ValueError(f'uzero.{name}: {msg}') from None


def _key(e: KeyError) -> str:
    return repr(e.args[0]) if e.args else '(unnamed)'


def _omega(omega) -> float:
    w = float(omega)
    if not np.isfinite(w):
        raise ValueError(f'omega = {omega!r} must be finite')
    return w


def _no_loop(loop_time_s) -> None:
    if loop_time_s is not None:
        raise ValueError(
            'a loop (loop_time_s) is not defined at u = 0, where every '
            'precursor family is local; use flowing')


def _static_medium(medium: dict) -> dict:
    """Group arrays of a medium whose salt speed is exactly 0."""
    try:
        p = _group_arrays(medium)
    except KeyError as e:
        raise ValueError(
            f'medium has no key {_key(e)} (required: D, v, sigma_a, '
            'nu_sigma_f, u)') from None
    if p['u'] != 0.0:
        raise ValueError(
            f'medium u = {p["u"]!r} must be exactly 0; a nonzero fuel speed '
            'is flowing')
    return p


def _families(precursors, G: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    precursors = list(precursors)
    try:
        check_precursors(precursors)
        betas, chis = _precursor_arrays(precursors, G)
        lambdas = np.array([float(pr['lambda']) for pr in precursors])
    except KeyError as e:
        raise ValueError(
            f'a precursor family has no key {_key(e)} (required: beta, '
            'lambda)') from None
    return betas, chis, lambdas


def _mesh(mesh) -> Mesh1D:
    if not isinstance(mesh, Mesh1D):
        raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
    return mesh


def _delayed_fission(nsf: np.ndarray, betas: np.ndarray, chis: np.ndarray,
                     lambdas: np.ndarray, s: complex) -> np.ndarray:
    """F_d[g, h] = sum_i chi_ig beta_ih nu_sigma_f,h lambda_i/(lambda_i + s)."""
    G = nsf.shape[0]
    Fd = np.zeros((G, G), dtype=complex)
    for i, lam in enumerate(lambdas):
        gain = lam/(lam+s)
        Fd += np.outer(chis[i], betas[i]*nsf*gain)
    return Fd


def _neutron_ode(p: dict, betas: np.ndarray, chis: np.ndarray,
                 lambdas: np.ndarray, omega: float) -> np.ndarray:
    """Constant-coefficient matrix of (phi_g, J_g), precursors eliminated.

    The prompt rows are those of flowing._a_matrix (J = +D phi', prompt
    fission written -chi nu_sigma_f + chi beta nu_sigma_f). The delayed
    fission F_d is subtracted from every J_g row.
    """
    G = p['G']
    s = 1j*omega
    a = np.zeros((2*G, 2*G), dtype=complex)
    chi_p, nsf, S = p['chi_prompt'], p['nu_sigma_f'], p['scatter']
    births = [float(betas[:, h].sum()) for h in range(G)]
    Fd = _delayed_fission(nsf, betas, chis, lambdas, s)
    for g in range(G):
        outsc = float(S[:, g].sum()-S[g, g])
        a[2*g, 2*g+1] = 1.0/p['D'][g]
        a[2*g+1, 2*g] = (s/p['v'][g]+p['sigma_a'][g]+outsc
                         -chi_p[g]*nsf[g]+chi_p[g]*births[g]*nsf[g])
        for h in range(G):
            if h != g:
                a[2*g+1, 2*h] = (-S[g, h]-chi_p[g]*nsf[h]
                                 +chi_p[g]*births[h]*nsf[h])
        a[2*g+1, 0:2*G:2] -= Fd[g]
    return a


def _concentrations(betas: np.ndarray, nsf: np.ndarray, lambdas: np.ndarray,
                    omega: float, phi: np.ndarray) -> np.ndarray:
    """C_i = sum_h beta_ih nu_sigma_f,h phi_h / (lambda_i + i omega).

    phi is (npoints, G). Returns (C, npoints).
    """
    C = betas.shape[0]
    out = np.zeros((C, phi.shape[0]), dtype=complex)
    if C == 0:
        return out
    s = 1j*omega
    weighted = phi*nsf
    for i, lam in enumerate(lambdas):
        out[i] = (weighted*betas[i]).sum(axis=1)/(lam+s)
    return out


def coupled_block(mesh: Mesh1D, medium: dict, precursors: list[dict],
                  omega: float = 0.0, *, left: str = 'reflecting',
                  right: str = 'reflecting', gamma_left=None, gamma_right=None,
                  loop_time_s=None) -> sp.csc_matrix:
    """Finite-volume block at u = 0, shape (n*(G+C), n*(G+C)).

    State order phi_1..phi_G, C_1..C_C, one value per cell, as in
    flowing.coupled_block. The neutron rows are flowing._neutron_block.
    Precursor row i is (lambda_i + i omega) C_i - sum_h beta_ih
    nu_sigma_f,h phi_h. No loop. medium['u'] must be exactly 0.
    """
    name = 'coupled_block'
    with _named(name):
        _no_loop(loop_time_s)
        mesh = _mesh(mesh)
        w = _omega(omega)
        p = _static_medium(medium)
        G, n = p['G'], mesh.n_cells
        betas, chis, lambdas = _families(precursors, G)
        C = len(lambdas)
        cells = {k: np.repeat(p[k][:, None], n, axis=1)
                 for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
        nb = _neutron_block(mesh, cells['D'], cells['v'], cells['sigma_a'],
                            cells['nu_sigma_f'], cells['chi_prompt'],
                            p['scatter'], betas, G, w, left, right,
                            gamma_left, gamma_right)
        if C == 0:
            return sp.csc_matrix(nb)
        s = 1j*w
        blocks = []
        for g in range(G):
            blocks.append([nb[g*n:(g+1)*n, h*n:(h+1)*n] for h in range(G)]
                          +[sp.csc_matrix(-chis[i, g]*lambdas[i]
                                          *sp.eye(n, format='csc', dtype=complex))
                            for i in range(C)])
        for i in range(C):
            row = [sp.csc_matrix(sp.diags(-betas[i, g]*cells['nu_sigma_f'][g],
                                          0, format='csc', dtype=complex))
                   for g in range(G)]
            for j in range(C):
                if j == i:
                    row.append(sp.csc_matrix(
                        (lambdas[i]+s)*sp.eye(n, format='csc', dtype=complex)))
                else:
                    row.append(sp.csc_matrix((n, n), dtype=complex))
            blocks.append(row)
        return sp.csc_matrix(sp.bmat(blocks, format='csc'))


def solve_coupled(mesh: Mesh1D, medium: dict, precursors: list[dict],
                  omega: float = 0.0, *, source_n=None, source_c=None,
                  left: str = 'reflecting', right: str = 'reflecting',
                  gamma_left=None, gamma_right=None, loop_time_s=None) -> tuple:
    """Solve the u = 0 block. source_n follows flowing._source_layout.
    source_c is the local precursor source, a sequence of exactly C
    entries, one per family (each a scalar or one value per cell), on the
    right-hand side of (lambda_i + i omega) C_i - sum_h beta_ih
    nu_sigma_f,h phi_h; any other layout raises ValueError
    (flowing._precursor_source_entries). A 1-D array of length n = C is
    read as one scalar per family.

    Returns (phi, C): phi a length-n array for one group, else a list of
    G such arrays; C a list of C length-n arrays.
    """
    name = 'solve_coupled'
    with _named(name):
        _no_loop(loop_time_s)
        mesh = _mesh(mesh)
        p = _static_medium(medium)
        G, C = p['G'], len(precursors)
        n = mesh.n_cells
        b = np.zeros(n*(G+C), dtype=complex)
        _fill_source_n(b, G, n, source_n)
        if source_c is not None:
            for k, src in enumerate(_precursor_source_entries(source_c, C, n)):
                b[n*(G+k):n*(G+k+1)] = src
        x = spsolve(coupled_block(mesh, medium, precursors, omega, left=left,
                                   right=right, gamma_left=gamma_left,
                                   gamma_right=gamma_right), b)
        phi = [x[g*n:(g+1)*n] for g in range(G)]
        C_ = [x[(G+k)*n:(G+k+1)*n] for k in range(C)]
        return (phi[0] if G == 1 else phi, C_)


def _length(length) -> float:
    L = float(length)
    if not (np.isfinite(L) and L > 0.):
        raise ValueError(f'length = {length!r} must be finite and positive (cm)')
    return L


def _points(x, L: float) -> np.ndarray:
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    if xs.ndim != 1 or not np.all(np.isfinite(xs)) or np.any(xs < 0.) \
            or np.any(xs > L):
        raise ValueError(f'x must be finite points in [0, {L:g}]')
    return xs


def _reference_model(medium, precursors, length, left, right) -> dict:
    p = _static_medium(medium)
    G = p['G']
    betas, chis, lambdas = _families(precursors, G)
    return dict(p=p, G=G, C=len(lambdas), betas=betas, chis=chis,
                lambdas=lambdas, L=_length(length), bc=_expm_bc(left, right))


def _shoot(m: dict, omega: float, x0: float, group: int, strength: complex,
           refine: int):
    """Node bundle (segs, A, y) of the point-source problem. The jump
    [J_group] = -strength sits on the node at x0 (the state just
    downstream of the source)."""
    p, G, L = m['p'], m['G'], m['L']
    pieces = [(0.0, x0, p), (x0, L, p)]
    A = _neutron_ode(p, m['betas'], m['chis'], m['lambdas'], omega)
    rate = _growth_rate(A)
    layout = _ms_layout(pieces, [rate, rate], refine)
    if layout is None:
        raise ValueError(
            'the medium is too stiff for the multiple-shooting layout '
            f'(over {_MS_MAX_SEGS} segments)')
    segs, hs = layout
    trans = [la.expm(A*hs[r]) for r in range(2)]
    n = 2*G
    nn = len(segs)+1
    rows: list = []
    cols: list = []
    vals: list = []
    for g in range(G):
        k0, kL = _face_component(m['bc'], g)
        rows += [g, G+g]
        cols += [k0, (nn-1)*n+kL]
        vals += [1.0, 1.0]
    big = _ms_matrix(rows, cols, vals, [trans[r] for r, _ in segs], n, nn)
    j0 = next(j for j, (r, xn) in enumerate(segs)
              if pieces[r][0] == x0 and xn == x0)
    rhs = np.zeros(n*nn, dtype=complex)
    rhs[n*j0+2*group+1] = -strength
    try:
        y = splu(big).solve(rhs).reshape(nn, n)
    except RuntimeError:
        raise ValueError(
            f'the source problem is singular at omega = {omega:g}') from None
    if not np.all(np.isfinite(y)):
        raise ValueError(
            f'the source problem has no finite solution at omega = {omega:g}')
    return segs, A, y


def _bundle_points(bundle, xs: np.ndarray) -> np.ndarray:
    segs, A, y = bundle
    return _ms_points(segs, [A, A], y, xs)


def _pack(m: dict, omega: float, state: np.ndarray) -> tuple:
    """(packed columns, phi (npoints, G), J (npoints, G), C (C, npoints))."""
    G = m['G']
    phi = state[:, 0:2*G:2]
    J = state[:, 1:2*G:2]
    C = _concentrations(m['betas'], m['p']['nu_sigma_f'], m['lambdas'],
                        omega, phi)
    parts = [phi, J]
    if C.shape[0]:
        parts.append(C.T)
    return np.concatenate(parts, axis=1), phi, J, C


def _shape(a: np.ndarray, G: int):
    return a[0] if G == 1 else a


def _no_family(family) -> None:
    if family is not None:
        raise ValueError(
            'a precursor-row source (family) is not defined on the u = 0 '
            'reference: the precursors are eliminated, and a point source '
            'is a neutron source (group=)')


def _point(medium, precursors, length, x, x0, omega, group, left, right,
           strength, family, loop_time_s) -> dict:
    _no_loop(loop_time_s)
    _no_family(family)
    m = _reference_model(medium, precursors, length, left, right)
    G, C = m['G'], m['C']
    _, j = _source_kind(G, C, group, None)
    w = _omega(omega)
    x0 = float(x0)
    if not (np.isfinite(x0) and 0. < x0 < m['L']):
        raise ValueError(
            f'x0 = {x0!r} must lie inside the slab, 0 < x0 < {m["L"]:g}')
    xs = _points(x, m['L'])
    q = complex(strength)
    if not np.isfinite(q):
        raise ValueError('strength must be finite')
    one = _shoot(m, w, x0, j, q, 1)
    two = _shoot(m, w, x0, j, q, 2)
    probe = _probe_x(m['L'])
    sets = np.concatenate([probe, xs])
    a = _bundle_points(one, sets)
    b = _bundle_points(two, sets)
    packed_a, _, _, _ = _pack(m, w, a)
    packed_b, _, _, _ = _pack(m, w, b)
    err = _NULL_EST_FACTOR*_component_discrepancy(packed_a, packed_b)
    if not err <= _NULL_TOL:
        raise ValueError(
            f'the point-source response at omega = {w:g} rad/s is numerically '
            f'undetermined: its estimated error {_estimate_text(err)} (each '
            'flux, current and precursor component relative to its own '
            f'maximum, worst component; {_NULL_EST_FACTOR:g} x its difference '
            'from the same solve with every segment halved, at the 401 probe '
            f'points and the points x) exceeds {_NULL_TOL:.0e}')
    _, phi, J, Cx = _pack(m, w, a[probe.size:])
    return dict(phi=_shape(phi.T, G), J=_shape(J.T, G), C=Cx,
                error_estimate=float(err), _D=m['p']['D'], _group=j)


def point_source_response(medium: dict, precursors: list[dict], length: float,
                          x, x0: float, omega: float, *, group: int, left: str,
                          right: str, strength: complex = 1.0, family=None,
                          loop_time_s=None) -> dict:
    """Exact u = 0 response at the points x to a neutron point source of
    ``strength`` in group ``group`` at 0 < x0 < length.

    The state (phi_g, J_g), J = +D phi', jumps by [J_group] = -strength
    and is otherwise propagated by multiple shooting. At x0 the returned
    value is the downstream one. Uniform medium. Faces ``left`` and
    ``right`` are reflecting or zero_flux. A precursor-row source
    (family=) raises ValueError.

    error_estimate is 1.25 times the largest per-component difference
    from the same solve with every segment halved. Above 1e-3:
    ValueError. Returns {'phi', 'J', 'C', 'error_estimate'}; phi and J
    are (G, nx), 1-D for one group, and C is (C, nx).
    """
    name = 'point_source_response'
    with _named(name):
        r = _point(medium, precursors, length, x, x0, omega, group, left,
                   right, strength, family, loop_time_s)
        r.pop('_D')
        r.pop('_group')
        return r


def green_function(medium: dict, precursors: list[dict], length: float, x,
                   x0: float, omega: float, *, form: str, group: int,
                   left: str, right: str, family=None,
                   loop_time_s=None) -> dict:
    """Exact u = 0 Green's function at the points x for a unit neutron
    point source in group ``group`` at x0.

    form='D': G_D = -response (the balance multiplied by D).
    form='grad2': that column times D of the source group. form has no
    default. Returns {'phi', 'C', 'error_estimate'}.
    """
    name = 'green_function'
    with _named(name):
        _green_form(form)
        r = _point(medium, precursors, length, x, x0, omega, group, left,
                   right, 1.0, family, loop_time_s)
        f = -1.0
        if form == 'grad2':
            f = -float(r['_D'][r['_group']])
        return dict(phi=np.asarray(r['phi'])*f, C=np.asarray(r['C'])*f,
                    error_estimate=r['error_estimate'])
