"""Coupled 1D flowing-fuel reference: 1-group and multi-group steady/harmonic states.

Constant- or piecewise-constant coefficients (material regions), one external
return loop with travel time tau and return fraction r,
H_i(s) = r*exp(-(lambda_i+s)*tau). Harmonic convention exp(+i omega t).

Two independent spatial solvers share the same continuous problem:

* finite-volume block assembly: FV leakage per group (conservative
  interface conductance: the harmonic-mean D over the centre distance, or,
  at a face where both the cell widths and D differ, the two half-cell
  resistances in series, see ``leakage``; second order in the interior and
  at reflecting faces, first order at vacuum and Robin faces) and
  first-order upwind cell-average balances for precursors;
* matrix-exponential reference: the constant-coefficient BVP in the state
  (phi_g, J_g, C_i) with J_g = D_g*phi_g', composed piecewise across material
  regions, with manufactured sources (uniform per region plus a shared
  sinusoid per group).

Boundary conventions (1D slab, per group). J is the module's state current
J = +D*phi' (the negative of the physical net current -D*phi'), so leakage
out of either face reads J(0) > 0 and J(L) < 0:
* reflecting: J(0)=0, J(L)=0;
* vacuum (toy linear-extrapolation rule, extrapolation distance
  d = 0.7105*D): J(0) = +g*phi(0), J(L) = -g*phi(L) with g = D/d = 1/0.7105
  for every D (dimensionless, independent of D). The flux extrapolates
  linearly to zero a distance d outside each face: phi(-d) = phi(0) -
  d*phi'(0) = 0 gives D*phi'(0) = (D/d)*phi(0). 0.7105*D is a toy distance,
  not the Milne value 0.7104*lambda_tr = 2.131*D;
* robin: J(0) = +g_L*phi(0), J(L) = -g_R*phi(L) with user-supplied g
  (extrapolation distance D/g);
* zero_flux: phi(0) = 0, phi(L) = 0 (the face is the extrapolated
  boundary of the literature's bare slabs). The FV face
  current is the half-cell difference J(0) = +2*D_0*phi_0/dx_0,
  J(L) = -2*D_n*phi_n/dx_n (the face value 0 a half cell from the boundary
  cell's centre; second order, since phi'' vanishes with phi at the face
  of a source-free cell).

The matrix-exponential reference (and shooting) implements reflecting
(J_g(0) = J_g(L) = 0) and zero_flux (phi_g(0) = phi_g(L) = 0) faces, per
face (keywords left / right, default reflecting; _boundary_system and its
multiple-shooting duplicates); vacuum and Robin conditions exist on the
finite-volume side only and are checked against analytic solutions. Both
solvers share the exp(+i omega t) harmonic convention and the
loop_time_s=None => open-inlet (H=0) semantics.

Fission (every solver, reference, scan and check of this module, and
shooting, mpact and perturbations): prompt neutrons are born with the
medium's prompt fission spectrum chi_prompt (one value per group, finite,
>= 0, summing to 1 within 1e-12), delayed neutrons with each precursor
family's spectrum chi_i. The prompt production born in group g is
chi_prompt,g * sum_h (1 - beta_h) nu_sigma_f,h phi_h (beta_h = sum_i
beta_ih), the precursor birth sum_h beta_ih nu_sigma_f,h phi_h; the steady
state is the same system at omega = 0 (prompt plus delayed: full fission).
chi_prompt is required for G >= 2 (no default spectrum; there is no
in-group mode); for 1 group it is optional and exactly [1.0], and the
1-group arithmetic is the in-group one bit for bit.

The solver split is: a stagnant YAML case (`u=0`) goes through
`operators`/`reference`/`noise`; a case with a `flowing:` section goes
through this module; `u=0` is rejected here.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from scipy.sparse.linalg import spsolve, splu
from .mesh import Mesh1D
from .operators import check_precursors
from .transport import precursor_operator, loop_transfer

_VACUUM_GAMMA = 1.0/0.7105
_BOUNDS = ('reflecting', 'vacuum', 'robin', 'zero_flux')
# faces of the matrix-exponential reference, the scans and shooting
_EXPM_BOUNDS = ('reflecting', 'zero_flux')
_REFLECTING = ('reflecting', 'reflecting')


def _bckw(bc: tuple[str, str]) -> dict:
    """bc as a keyword argument of an internal call, only for a face pair
    other than the default: the reflecting call stays the one it was before
    zero_flux existed, argument for argument."""
    return {} if tuple(bc) == _REFLECTING else {'bc': tuple(bc)}


def _lrkw(bc: tuple[str, str]) -> dict:
    """left/right keywords of a public call, likewise only when not both
    reflecting."""
    return {} if tuple(bc) == _REFLECTING else {'left': bc[0], 'right': bc[1]}


def _expm_bc(left: str, right: str) -> tuple[str, str]:
    """(left, right) faces of the matrix-exponential machinery: reflecting
    (J_g = 0) or zero_flux (phi_g = 0) per face; vacuum and robin exist on
    the finite-volume side only (ValueError)."""
    for name, b in (('left', left), ('right', right)):
        if b not in _EXPM_BOUNDS:
            raise ValueError(
                f'{name} boundary {b!r}: the matrix-exponential reference, the '
                'criticality scans and shooting implement '
                f'{_EXPM_BOUNDS} faces only (vacuum and robin are finite-volume '
                'faces: coupled_block, solve_coupled, leakage)')
    return (left, right)


# ---------------------------------------------------------------------------
# parameter normalization
# ---------------------------------------------------------------------------

_SPECTRUM_TOL = 1e-12


def _spectrum_error(G: int) -> str:
    return ('chi_prompt is the prompt fission spectrum: one finite, '
            f'nonnegative value per group (G = {G}) summing to 1 (within '
            f'{_SPECTRUM_TOL:.0e}), e.g. [1.0, 0.0] for two groups with every '
            'prompt fission neutron born fast')


def _chi_prompt_spectrum(val, G: int, name: str = 'medium chi_prompt') -> np.ndarray:
    """The medium's prompt fission spectrum chi_prompt as a (G,) array.
    Required for G >= 2 (None raises ValueError: there is no default
    spectrum); optional for G = 1, where it defaults to [1.0] and, when
    given, must be exactly [1.0]. Otherwise one finite, nonnegative value
    per group with |sum - 1| <= 1e-12 (the rule of the delayed chi)."""
    if val is None:
        if G == 1:
            return np.ones(1)
        raise ValueError(f'{name} is required for G = {G} groups: '
                         + _spectrum_error(G))
    chi = np.atleast_1d(np.asarray(val, dtype=float))
    if chi.shape != (G,) or not np.all(np.isfinite(chi)) or np.any(chi < 0) \
            or abs(chi.sum()-1.) > _SPECTRUM_TOL:
        raise ValueError(f'{name} = {np.asarray(val).tolist()} is invalid: '
                         + _spectrum_error(G))
    if G == 1 and chi[0] != 1.:
        raise ValueError(f'{name} = {chi.tolist()}: a one-group prompt '
                         'spectrum is exactly [1.0] (or omit it)')
    return chi


def _chi_prompt_cells(val, G: int, n: int) -> np.ndarray:
    """Per-cell prompt fission spectrum (G, n) for the per-cell arrays APIs
    (coupled_block_arrays, solve_coupled_arrays, mpact.BasisState,
    perturbations). A 1-D input is always one value per group (a spectrum,
    the same in every cell), so the G == n ambiguity rule of the
    coefficients does not apply; a 2-D input must be (G, n), each cell's
    column a spectrum. Required for G >= 2; for G = 1 optional and exactly
    1.0 in every cell (_chi_prompt_spectrum's rules, per cell)."""
    if val is None or np.ndim(val) <= 1:
        return np.repeat(_chi_prompt_spectrum(val, G, 'chi_prompt')[:, None],
                         n, axis=1)
    a = np.asarray(val, dtype=float)
    if a.shape != (G, n):
        raise ValueError(f'chi_prompt of shape {a.shape} must be one value '
                         f'per group, (G,) = ({G},), or per group and cell, '
                         f'(G, n) = ({G}, {n})')
    for col in np.unique(a, axis=1).T:      # each distinct cell spectrum
        _chi_prompt_spectrum(col, G, 'chi_prompt of a cell')
    return a


def _group_arrays(medium: dict) -> dict:
    """Normalize a medium dict to per-group arrays. Scalars are 1-group.
    D and v must be finite and positive; sigma_a and nu_sigma_f finite and
    nonnegative per group (a non-fissile reflector has nu_sigma_f = 0, a
    pure scatterer sigma_a = 0). chi_prompt, the prompt fission spectrum,
    is required for G >= 2 and optional (exactly [1.0]) for 1 group
    (_chi_prompt_spectrum); a non-fissile medium carries one too."""
    def arr(name: str, positive: bool) -> np.ndarray:
        val = medium[name]
        out = np.atleast_1d(np.asarray(val, dtype=float))
        if out.ndim != 1 or out.size < 1:
            raise ValueError(f'medium {name} must be a scalar or a 1-D list')
        if not np.all(np.isfinite(out)) or np.any(out <= 0 if positive else out < 0):
            raise ValueError(f'medium {name} must be finite and '
                             + ('positive' if positive else 'nonnegative'))
        return out
    D, v = arr('D', True), arr('v', True)
    sa, nusf = arr('sigma_a', False), arr('nu_sigma_f', False)
    G = D.size
    if v.size != G or sa.size != G or nusf.size != G:
        raise ValueError('D, v, sigma_a, nu_sigma_f must have the same group count')
    u = float(medium['u'])
    if not np.isfinite(u) or u < 0:
        raise ValueError('medium u must be finite and nonnegative')
    S = medium.get('scatter')
    if S is None:
        S = np.zeros((G, G))
    else:
        S = np.asarray(S, dtype=float)
        if S.shape != (G, G) or not np.all(np.isfinite(S)) or np.any(S < 0):
            raise ValueError('scatter must be a finite nonnegative G x G matrix')
    chi = _chi_prompt_spectrum(medium.get('chi_prompt'), G)
    return dict(D=D, v=v, sigma_a=sa, nu_sigma_f=nusf, u=u, scatter=S, G=G,
                chi_prompt=chi)


def _precursor_arrays(precursors: list[dict], G: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-group beta and chi for each family: (C, G) arrays. chi sums to 1."""
    C = len(precursors)
    betas = np.zeros((C, G))
    chis = np.zeros((C, G))
    for i, p in enumerate(precursors):
        beta = np.atleast_1d(np.asarray(p['beta'], dtype=float))
        if beta.size == 1:
            beta = np.full(G, beta[0])
        if beta.shape != (G,):
            raise ValueError('precursor beta must be a scalar or one value per group')
        chi = p.get('chi', [1.0] if G == 1 else None)
        if chi is None:
            raise ValueError('precursor chi (per group, summing to 1) is required for multi-group')
        chi = np.atleast_1d(np.asarray(chi, dtype=float))
        if chi.shape != (G,):
            raise ValueError('precursor chi must have one value per group')
        if not np.all(np.isfinite(chi)) or np.any(chi < 0) or abs(chi.sum()-1.) > 1e-12:
            raise ValueError('precursor chi must be finite, nonnegative, and sum to 1')
        betas[i] = beta
        chis[i] = chi
    return betas, chis


def _boundary_gammas(boundary: str, gamma, G: int, name: str = 'gamma') -> np.ndarray:
    """Per-group boundary coefficient g of J = +D*phi' = +-g*phi (see the
    module docstring). Vacuum is g = 1/0.7105 for every group and every D:
    the extrapolation distance d = 0.7105*D enters as g = D/d, so D cancels.
    (Dividing by the edge D again would give d = 0.7105*D**2.) gamma is
    ignored on a reflecting or vacuum face; on a robin face it is required
    (None raises ValueError, as in leakage(): a robin g has no default).
    A zero_flux face has no g (leakage() uses its half-cell current 2D/dx;
    gamma is ignored): zeros, like a reflecting face."""
    if boundary not in _BOUNDS:
        raise ValueError(f'boundary must be one of {_BOUNDS}, got {boundary!r}')
    if boundary in ('reflecting', 'zero_flux'):
        return np.zeros(G)
    if boundary == 'vacuum':
        return np.full(G, _VACUUM_GAMMA)
    if gamma is None:
        raise ValueError(f'{name} is required for a robin boundary')
    g = np.atleast_1d(np.asarray(gamma, dtype=float))
    if g.size == 1:
        g = np.full(G, g[0])
    if g.shape != (G,) or not np.all(np.isfinite(g)) or np.any(g < 0):
        raise ValueError('robin gamma must be finite and nonnegative (scalar or per group)')
    return g


def _ambiguous(name: str, n: int) -> str:
    return (f'{name}: a 1-D array of length {n} is ambiguous when the group '
            f'count equals the cell count (G = n_cells = {n}): it reads as one '
            'value per group or one per cell; pass an explicit (G, n) array '
            '(or a scalar)')


def _per_cell(val, G: int, n: int, name: str) -> np.ndarray:
    """Per-group per-cell array (G, n) from scalar / per-group / per-cell input.
    A 1-D input of size n is per cell and one of size G (G != n) per group.
    When G == n >= 2 a 1-D input of that size reads either way and raises
    ValueError: pass an explicit (G, n) array (or a scalar). An input of
    more than two dimensions raises ValueError."""
    a = np.asarray(val, dtype=float)
    if a.ndim > 2:
        raise ValueError(f'{name} must be a scalar, 1-D or (G, n), not '
                         f'{a.ndim}-D of shape {a.shape}')
    if a.ndim == 0:
        return np.full((G, n), float(a))
    if a.ndim == 2:
        if a.shape == (G, n):
            return a
        raise ValueError(f'{name} must have shape (G, n) when 2-D')
    a = a.ravel()
    if a.size == n and G == n and n > 1:
        raise ValueError(_ambiguous(name, n))
    if a.size == G and G != n:
        return np.repeat(a[:, None], n, axis=1)
    if a.size == n:
        return np.repeat(a[None, :], G, axis=0)
    raise ValueError(f'{name} must be a scalar, one per group, or one per cell')


def _group_count(D, n: int, groups=None, scatter=None, precursors=(),
                 chi_prompt=None) -> int:
    """Group count of the per-cell arrays API: `groups` when the caller
    states it; else the leading dimension of a 2-D D; else 1 for a scalar or
    a 1-D D of length n (per cell, 1-group); else the length of D (one value
    per group). A 1-D D of length n >= 2 next to an n x n scatter (or a
    per-cell n x n x n one), length-n precursor beta/chi or a chi_prompt
    for n groups (1-D of length n, or 2-D with n rows) would also read as
    n groups: that raises ValueError (pass (G, n) arrays; a scalar D counts
    as 1 group, so for G groups it also needs groups=G). A D of more than
    two dimensions raises ValueError."""
    if np.ndim(D) > 2:
        raise ValueError(f'D must be a scalar, 1-D or (G, n), not {np.ndim(D)}-D '
                         f'of shape {np.shape(D)}')
    if groups is not None:
        if isinstance(groups, bool) or int(groups) != groups or groups < 1:
            raise ValueError('groups must be a positive integer')
        return int(groups)
    a = np.asarray(D, dtype=float)
    if a.ndim == 2:
        return int(a.shape[0])
    a = a.ravel()
    if a.size == 1:
        return 1
    if a.size == n:
        many = (scatter is not None and np.shape(scatter) in ((n, n), (n, n, n))) or any(
            np.size(p['beta']) == n or np.size(p.get('chi', 1.)) == n
            for p in precursors) or (
            chi_prompt is not None and np.ndim(chi_prompt) in (1, 2)
            and np.shape(chi_prompt)[0] == n)
        if many:
            raise ValueError(_ambiguous('D', n)+'; a scalar D for G groups also needs groups=G')
        return 1
    return int(a.size)


# ---------------------------------------------------------------------------
# finite-volume assembly
# ---------------------------------------------------------------------------

def _face_gamma(boundary: str, gamma, name: str) -> float:
    """g of one vacuum/robin face for leakage(): None is the vacuum value
    on a vacuum face (an error on a robin face); explicit values as given."""
    if gamma is None:
        if boundary == 'vacuum':
            return _VACUUM_GAMMA
        raise ValueError(f'{name} is required for a robin boundary')
    g = float(gamma)
    if not np.isfinite(g) or g < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return g


def _face_conductance(dx_a, dx_b, D_a, D_b, c) -> tuple[np.ndarray, np.ndarray]:
    """(num, den) of the interior face between cells a and b (widths dx_a,
    dx_b, centre distance c); num/den is the conductance of leakage().
    Where both the widths and D differ (exact float !=): num = 2 D_a D_b,
    den = dx_a D_b + dx_b D_a, the two half-cell resistances in series.
    Elsewhere: num = 2 D_a D_b/(D_a + D_b), the harmonic mean, den = c.
    The pair is not divided here, so that a caller keeps its own order of
    operations. The arrays broadcast."""
    series = (dx_a != dx_b) & (D_a != D_b)
    twice = 2.0*D_a*D_b
    return (np.where(series, twice, twice/(D_a+D_b)),
            np.where(series, dx_a*D_b+dx_b*D_a, c))


def leakage(mesh: Mesh1D, D, left: str = 'reflecting', right: str = 'reflecting',
            gamma_left: float | None = None,
            gamma_right: float | None = None) -> sp.csc_matrix:
    """FV div(D grad) for a per-cell diffusion coefficient D (same sign
    convention as mesh.laplacian_reflecting), conservative interface
    conductance. Between cells i and i + 1 (widths dx_i, dx_(i+1)): where
    both the widths and D differ (exact float !=) the conductance is K =
    2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i), the two half-cell
    resistances in series (flux continuity),
    K/dx_i on row i and K/dx_(i+1) on row i + 1; otherwise the harmonic mean
    D_f = 2 D_i D_(i+1)/(D_i + D_(i+1)) over the centre distance c_i, D_f/
    c_i/dx_i and D_f/c_i/dx_(i+1), bit for bit as before (the two forms are
    equal in exact arithmetic there). With equal widths, or equal D, at
    every face the operator is the harmonic-mean one bit for bit; widths
    equal only physically (last bits differ) take K at a D jump, where the
    two forms differ at the 1e-16 level. Boundary face currents use J =
    +D*phi':
    reflecting (J=0 via mirror cell), vacuum (J = +g*phi(0) at the left end,
    J = -g*phi(L) at the right end, g = 1/0.7105, i.e. extrapolation distance
    0.7105*D), robin (same form, user g). The boundary cell's phi stands in
    for the face value, so these faces are first order; each removes
    g*phi/dx from the boundary cell (diag -= g/dx). zero_flux (phi = 0 on
    the face): the half-cell current J(0) = +2*D_0*phi_0/dx_0, J(L) =
    -2*D_n*phi_n/dx_n, i.e. diag -= 2*D_b/dx_b**2 (the boundary cell's D
    and width), second order.

    gamma_left / gamma_right: g of that face. None (default) means the
    vacuum value 1/0.7105 on a vacuum face and is an error on a robin face
    (a robin g has no default); an explicit value is used as given on a
    vacuum or robin face; ignored on a reflecting or zero_flux face."""
    D = np.asarray(D, dtype=float)
    n = mesh.n_cells
    if D.shape != (n,) or not np.all(np.isfinite(D)) or np.any(D <= 0):
        raise ValueError('D must be one positive finite value per cell')
    for b in (left, right):
        if b not in _BOUNDS:
            raise ValueError(f'boundary must be one of {_BOUNDS}, got {b!r}')
    dx = mesh.cell_widths
    c = np.diff(mesh.cell_centers)
    diag = np.zeros(n)
    num, den = _face_conductance(dx[:-1], dx[1:], D[:-1], D[1:], c)
    upper = num/den/dx[:-1]
    lower = num/den/dx[1:]
    diag[:-1] -= upper
    diag[1:] -= lower
    if left == 'zero_flux':
        diag[0] -= 2.0*D[0]/dx[0]/dx[0]
    elif left != 'reflecting':
        gL = _face_gamma(left, gamma_left, 'gamma_left')
        diag[0] -= gL/dx[0]
    if right == 'zero_flux':
        diag[-1] -= 2.0*D[-1]/dx[-1]/dx[-1]
    elif right != 'reflecting':
        gR = _face_gamma(right, gamma_right, 'gamma_right')
        diag[-1] -= gR/dx[-1]
    return sp.diags([lower, diag, upper], [-1, 0, 1], format='csc')  # type: ignore[return-value, arg-type]


def _neutron_block(mesh: Mesh1D, D, v, sigma_a, nu_sigma_f, chi_prompt,
                   scatter: np.ndarray, betas: np.ndarray, G: int, omega: float,
                   left: str, right: str, gamma_left, gamma_right) -> sp.csc_matrix:
    """Neutron FV block (n*G x n*G), no precursor rows. Per-cell (G, n)
    arrays (chi_prompt included). Block (g, h) carries the prompt fission
    born in g from fission in h, -chi_prompt,g (1 - beta_h) nu_sigma_f,h,
    written -chi_g*nu_sigma_f,h + chi_g*beta_h*nu_sigma_f,h so that one
    group (chi = 1) is the in-group arithmetic bit for bit; the diagonal
    block also carries s/v_g + sigma_a,g + out-scatter_g and the leakage,
    an off-diagonal one the scattering -scatter[g, h]. scatter: (G, G),
    uniform, or (G, G, n), per cell (scatter[g, h, i] the transfer h -> g in
    cell i; _neutron_block_cells)."""
    n = mesh.n_cells
    s = 1j*omega
    gl = _boundary_gammas(left, gamma_left, G, 'gamma_left')
    gr = _boundary_gammas(right, gamma_right, G, 'gamma_right')
    births = [float(betas[:, h].sum()) for h in range(G)]
    if scatter.ndim == 3:
        return _neutron_block_cells(mesh, D, v, sigma_a, nu_sigma_f, chi_prompt,
                                    scatter, births, G, s, gl, gr, left, right)
    blocks = []
    for g in range(G):
        row = []
        outsc = float(scatter[:, g].sum()-scatter[g, g])
        chi = chi_prompt[g]
        coef = (s/v[g]+sigma_a[g]+outsc-chi*nu_sigma_f[g]
                +chi*births[g]*nu_sigma_f[g])
        Lg = leakage(mesh, D[g], left, right, float(gl[g]), float(gr[g]))
        for h in range(G):
            if h == g:
                row.append(sp.diags(coef, 0, shape=(n, n), format='csc')-Lg)
            else:
                off = (-scatter[g, h]-chi*nu_sigma_f[h]
                       +chi*births[h]*nu_sigma_f[h])
                row.append(sp.diags(off, 0, shape=(n, n), format='csc'))
        blocks.append(row)
    return sp.csc_matrix(sp.bmat(blocks, format='csc'))


def _cell_outscatter(scatter: np.ndarray, G: int, n: int) -> np.ndarray:
    """Out-scatter (G, n) of a per-cell scatter (G, G, n): cell i, group g,
    sum_g' scatter[g', g, i] - scatter[g, g, i]. Evaluated once per distinct
    cell matrix with the uniform branch's expression
    float(S[:, g].sum() - S[g, g]) on that (G, G) matrix S, so a per-cell
    scatter whose cells all equal a uniform S gives the uniform block's
    out-scatter bit for bit (any G)."""
    cols, inv = np.unique(scatter.reshape(G*G, n), axis=1, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    out = np.empty((G, cols.shape[1]))
    for j in range(cols.shape[1]):
        S = np.ascontiguousarray(cols[:, j]).reshape(G, G)
        for g in range(G):
            out[g, j] = float(S[:, g].sum()-S[g, g])
    return out[:, inv]


def _neutron_block_cells(mesh: Mesh1D, D, v, sigma_a, nu_sigma_f, chi_prompt,
                         scatter: np.ndarray, births: list, G: int, s: complex,
                         gl: np.ndarray, gr: np.ndarray, left: str,
                         right: str) -> sp.csc_matrix:
    """_neutron_block with a per-cell scatter (G, G, n), scatter[g, h, i]
    the transfer h -> g in cell i (orientation of the uniform (G, G) form):
    the same terms, with the out-scatter (_cell_outscatter) and the
    off-diagonal scattering -scatter[g, h, :] per cell."""
    n = mesh.n_cells
    outsc_cells = _cell_outscatter(scatter, G, n)
    blocks = []
    for g in range(G):
        row = []
        outsc = outsc_cells[g]
        chi = chi_prompt[g]
        coef = (s/v[g]+sigma_a[g]+outsc-chi*nu_sigma_f[g]
                +chi*births[g]*nu_sigma_f[g])
        Lg = leakage(mesh, D[g], left, right, float(gl[g]), float(gr[g]))
        for h in range(G):
            if h == g:
                row.append(sp.diags(coef, 0, shape=(n, n), format='csc')-Lg)
            else:
                off = (-scatter[g, h]-chi*nu_sigma_f[h]
                       +chi*births[h]*nu_sigma_f[h])
                row.append(sp.diags(off, 0, shape=(n, n), format='csc'))
        blocks.append(row)
    return sp.csc_matrix(sp.bmat(blocks, format='csc'))


def _scatter_arg(scatter, G: int, n: int) -> np.ndarray:
    """The scatter argument of the per-cell arrays API: None (no scattering,
    a (G, G) zero matrix), a uniform (G, G) matrix, or a per-cell (G, G, n)
    array scatter[to, from, cell]; finite and nonnegative. A per-cell array
    in another layout raises ValueError (a transposed (n, G, G) one named
    as such); when G == n every axis has length n and the layout cannot be
    checked: (G, G, n) is assumed."""
    if scatter is None:
        scatter = np.zeros((G, G))
    scatter = np.asarray(scatter, dtype=float)
    if scatter.ndim == 3 and scatter.shape != (G, G, n) and scatter.shape == (n, G, G):
        raise ValueError(f'scatter of shape {scatter.shape} is (n, G, G), cell first: '
                         f'pass the per-cell scatter as (G, G, n) = ({G}, {G}, {n}), '
                         'scatter[to, from, cell]')
    if scatter.shape not in ((G, G), (G, G, n)) or not np.all(np.isfinite(scatter)) \
            or np.any(scatter < 0):
        raise ValueError('scatter must be a finite nonnegative G x G matrix, or a '
                         f'per-cell (G, G, n) = ({G}, {G}, {n}) array scatter[to, from, '
                         f'cell]; got shape {scatter.shape}')
    return scatter


def coupled_block_arrays(mesh: Mesh1D, D, v, sigma_a, nu_sigma_f, u: float,
                         precursors: list[dict], omega: float = 0.0,
                         loop_time_s: float | None = None,
                         loop_transfer_ratio: float = 1.0, scatter=None,
                         left: str = 'reflecting', right: str = 'reflecting',
                         gamma_left=None, gamma_right=None,
                         groups: int | None = None,
                         chi_prompt=None) -> sp.csc_matrix:
    """Full (n*(G+C)) FV block. D, v, sigma_a, nu_sigma_f: per-cell values
    (scalar, per group, per cell, or (G, n)); D and v finite and positive,
    sigma_a and nu_sigma_f finite and nonnegative (zero in a non-fissile or
    non-absorbing region). groups: the group count G when the caller knows
    it; otherwise it is read from D (rows of a 2-D D; 1 for a scalar or a
    1-D D of length n, i.e. per cell; else the length of D). A 1-D input of
    length n is per cell, of length G (G != n) per group; when G == n >= 2
    it reads both ways and raises ValueError: pass (G, n) arrays (or
    scalars) for n groups on n cells.
    chi_prompt: the prompt fission spectrum, (G,) (one value per group, the
    same in every cell: a 1-D input is always per group) or (G, n) (per
    cell, each column a spectrum); required for G >= 2, optional and
    exactly 1.0 for 1 group (_chi_prompt_cells). The prompt production born
    in group g is chi_prompt,g * sum_h (1 - beta_h) nu_sigma_f,h phi_h.
    u: positive scalar. scatter: None (no scattering), a uniform (G, G)
    matrix scatter[to, from], or per cell, a (G, G, n) array
    scatter[to, from, cell] (each cell's matrix in the uniform form's
    orientation; finite, nonnegative; a cell-first (n, G, G) array raises
    ValueError, and when G == n the layout (G, G, n) is assumed). With
    every cell's matrix equal to a uniform S the block is the uniform
    one's bit for bit (_cell_outscatter).
    left / right: 'reflecting' (default), 'vacuum', 'robin' or 'zero_flux'
    (phi = 0 on the face, half-cell current 2D/dx; leakage()).
    gamma_left / gamma_right: robin g of that face (scalar or per group),
    required on a robin face (None raises ValueError, as in leakage());
    ignored on a reflecting, zero_flux or vacuum face (vacuum is
    g = 1/0.7105). The same holds for coupled_block, solve_coupled and
    solve_coupled_arrays.
    State order: phi_1..phi_G, C_1..C_C (per cell)."""
    n = mesh.n_cells
    G = _group_count(D, n, groups, scatter, precursors, chi_prompt)
    Da = _per_cell(D, G, n, 'D')
    va = _per_cell(v, G, n, 'v')
    sa = _per_cell(sigma_a, G, n, 'sigma_a')
    ns = _per_cell(nu_sigma_f, G, n, 'nu_sigma_f')
    chi_p = _chi_prompt_cells(chi_prompt, G, n)
    for name, a, positive in (('v', va, True), ('sigma_a', sa, False),
                              ('nu_sigma_f', ns, False)):
        if not np.all(np.isfinite(a)) or np.any(a <= 0 if positive else a < 0):
            raise ValueError(f'{name} must be finite and '
                             + ('positive' if positive else 'nonnegative'))
    if not np.isfinite(u) or u < 0:
        raise ValueError('medium u must be finite and nonnegative')
    if u == 0:
        raise ValueError('flowing.py requires positive velocity; for u = 0 use msrnoise.uzero, or '
                         'operators.noise_block for the one-group stagnant problem')
    check_precursors(precursors)
    C = len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    scatter = _scatter_arg(scatter, G, n)
    nb = _neutron_block(mesh, Da, va, sa, ns, chi_p, scatter, betas, G, omega,
                        left, right, gamma_left, gamma_right)
    blocks = []
    for g in range(G):
        blocks.append([nb[g*n:(g+1)*n, h*n:(h+1)*n] for h in range(G)]
                      +[sp.csc_matrix(
                          -chis[i, g]*precursors[i]['lambda']*sp.eye(n, format='csc'))
                        for i in range(C)])
    for i in range(C):
        row = []
        for g in range(G):
            row.append(sp.csc_matrix(sp.diags(-betas[i, g]*ns[g], 0, format='csc')))
        for j in range(C):
            if j == i:
                row.append(precursor_operator(mesh, u, precursors[i]['lambda'], omega,
                                              loop_time_s, loop_transfer_ratio))
            else:
                row.append(sp.csc_matrix((n, n)))
        blocks.append(row)
    return sp.csc_matrix(sp.bmat(blocks, format='csc'))


def coupled_block(mesh: Mesh1D, medium: dict, precursors: list[dict], omega: float = 0.0,
                  loop_time_s: float | None = None, loop_transfer_ratio: float = 1.0,
                  left: str = 'reflecting', right: str = 'reflecting',
                  gamma_left=None, gamma_right=None) -> sp.csc_matrix:
    """Full steady (omega=0) or harmonic block with upwind precursor transport.

    u must be positive. In the u -> 0 limit this block converges to
    operators.noise_block (the return entry and the upwind difference
    vanish); u=0 itself is rejected with a pointer to operators. The
    medium's per-group values are passed as explicit (G, n) arrays with the
    medium's group count, so G == n_cells is unambiguous here; its
    chi_prompt (required for G >= 2) is the prompt fission spectrum."""
    p = _group_arrays(medium)
    n = mesh.n_cells
    cells = {k: np.repeat(p[k][:, None], n, axis=1)
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    return coupled_block_arrays(mesh, cells['D'], cells['v'], cells['sigma_a'],
                                cells['nu_sigma_f'], p['u'], precursors, omega,
                                loop_time_s, loop_transfer_ratio, p['scatter'],
                                left, right, gamma_left, gamma_right,
                                groups=p['G'], chi_prompt=cells['chi_prompt'])


def neutron_block(mesh: Mesh1D, medium: dict, precursors: list[dict],
                  omega: float) -> sp.csc_matrix:
    """1-group neutron FV block:
    (s/v + sigma_a - (1-beta_T) nu_sigma_f) I - L, reflecting FV leakage."""
    p = _group_arrays(medium)
    if p['G'] != 1:
        raise ValueError('neutron_block is 1-group; use coupled_block for multi-group')
    check_precursors(precursors)
    n = mesh.n_cells
    betas, _ = _precursor_arrays(precursors, 1)
    coef = (1j*omega/p['v'][0]+p['sigma_a'][0]-p['nu_sigma_f'][0]
            +betas[:, 0].sum()*p['nu_sigma_f'][0])
    return (sp.diags(np.full(n, coef), 0, shape=(n, n), format='csc')
            -leakage(mesh, np.full(n, p['D'][0])))


def _source_layout(source_n, G: int, n: int) -> tuple[np.ndarray | None,
                                                       np.ndarray | None]:
    """The neutron volume source rule shared by the FV solves
    (solve_coupled, solve_coupled_arrays), the matrix-exponential reference
    (steady_source_cell_averages) and the multiple-shooting reference
    (shooting.harmonic_source_cell_averages). Returns (q_group, q_cell),
    exactly one not None: q_group (G,) is uniform over the cells, one value
    per group; q_cell (G, n) is per group and per cell (row g: group g).

    Accepted: a scalar or any one-element array (the same value in every
    group and cell); a 1-D array of length G (G != n), one value per group;
    a 1-D array of length n, one value per cell, for 1 group only; a
    (G, n) array. Everything else raises ValueError: a 1-D array of length
    G == n >= 2 reads both ways (ambiguous); a 1-D length-n array with
    G >= 2 does not say which group it drives (the FV solve used to raise
    while the expm and shooting references applied it to every group); a
    flat length n*G array (the FV solve used to read it as (G, n)
    flattened, the references raised) and a 2-D array of any other shape,
    a transposed (n, G) one included (the FV solve used to read it by its
    size alone and misread it). When G == n >= 2 a square (G, n) array is
    read as (G, n), row g holding group g's per-cell source: a transposed
    square array has the same shape and cannot be refused."""
    s = np.asarray(source_n, dtype=complex)
    if s.size == 1:
        return np.full(G, s.ravel()[0], dtype=complex), None
    if s.ndim == 1:
        if s.size == n == G:
            raise ValueError(_ambiguous('source_n', n))
        if s.size == G:
            return s.copy(), None
        if s.size == n and G == 1:
            return None, s[None, :].copy()
        if s.size == n:
            raise ValueError(
                f'source_n: a 1-D array of length n = {n} is one value per '
                f'cell, which holds for 1 group only; with G = {G} groups pass '
                '(G, n), row g holding group g\'s per-cell source')
    elif s.ndim == 2:
        if s.shape == (G, n):
            return None, s.copy()
        if s.shape == (n, G):
            raise ValueError(
                f'source_n of shape {s.shape} is (n, G), transposed: pass '
                f'(G, n) = ({G}, {n}), row g holding group g\'s per-cell source')
    raise ValueError(
        f'source_n of shape {s.shape} does not fit G = {G} groups on n = {n} '
        'cells: give a scalar, one value per group (1-D, length G), one per '
        'cell (1-D, length n, 1-group only), or pass (G, n) for a per-cell '
        'source (a flat length-n*G array is not accepted)')


def _fill_source_n(b: np.ndarray, G: int, n: int, source_n) -> None:
    """Write the neutron source into b[:n*G] (group g at b[g*n:(g+1)*n]).
    The accepted shapes are _source_layout's: a scalar or one-element
    array, one value per group (1-D, length G != n), one per cell (1-D,
    length n, 1-group only) or a (G, n) array; anything else raises
    ValueError (an ambiguous length G == n >= 2, a 1-D length-n source with
    G >= 2, a flat length-n*G or a transposed (n, G) array)."""
    if source_n is None:
        return
    q_group, q_cell = _source_layout(source_n, G, n)
    if q_cell is None:
        for g in range(G):
            b[g*n:(g+1)*n] = q_group[g]
    else:
        b[:n*G] = q_cell.ravel()


def solve_coupled(mesh: Mesh1D, medium: dict, precursors: list[dict], omega: float = 0.0,
                  loop_time_s: float | None = None, loop_transfer_ratio: float = 1.0,
                  source_n=None, source_c=None, left: str = 'reflecting',
                  right: str = 'reflecting', gamma_left=None,
                  gamma_right=None, *, source_inlet=None) -> tuple:
    """Direct block solve. source_n: neutron volume source, a scalar, one
    value per group, one per cell (1-group only) or a (G, n) array (any
    other shape raises ValueError, as does a 1-D source of length
    G == n_cells >= 2, which reads both ways; the rule of _source_layout,
    shared with steady_source_cell_averages and shooting). The group
    count is the medium's. source_c: conservative
    precursor volume source on the T C row (beta*nu_sf*phi + source_c), not
    the ODE form divided by u: exactly one entry per family, each a scalar
    or one value per cell (else ValueError; the rule of
    _precursor_source_entries, shared with steady_source_cell_averages).
    source_inlet: None (default; not entered) or one finite complex value per
    family, added as (u/dx_0) q_in on the upwind inlet row 0 of family i (the
    exact reference's source_inlet)."""
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    n = mesh.n_cells
    b = np.zeros(n*(G+C), dtype=complex)
    _fill_source_n(b, G, n, source_n)
    if source_c is not None:
        for k, s in enumerate(_precursor_source_entries(source_c, C, n)):
            b[n*(G+k):n*(G+k+1)] = s
    si = _source_inlet_arg(source_inlet, C)
    if si is not None:
        for k, q in enumerate(si):
            b[n*(G+k)] += p['u']/mesh.cell_widths[0]*q
    x = spsolve(coupled_block(mesh, medium, precursors, omega, loop_time_s,
                               loop_transfer_ratio, left, right, gamma_left,
                               gamma_right), b)
    phi = [x[g*n:(g+1)*n] for g in range(G)]
    C_ = [x[(G+k)*n:(G+k+1)*n] for k in range(C)]
    return (phi[0] if G == 1 else phi, C_)


def solve_coupled_arrays(mesh: Mesh1D, D, v, sigma_a, nu_sigma_f, u: float,
                         precursors: list[dict], omega: float = 0.0,
                         loop_time_s: float | None = None,
                         loop_transfer_ratio: float = 1.0, scatter=None,
                         source_n=None, source_c=None, left: str = 'reflecting',
                         right: str = 'reflecting', gamma_left=None,
                         gamma_right=None, groups: int | None = None,
                         chi_prompt=None, *, source_inlet=None) -> tuple:
    """Direct block solve for per-cell material coefficients (material
    interfaces). D: per cell (all groups) or (G, n); groups, the G == n
    rule, chi_prompt ((G,) or (G, n), required for G >= 2) and scatter
    ((G, G) uniform or (G, G, n) per cell, scatter[to, from, cell]) as in
    coupled_block_arrays. source_n and source_c as in solve_coupled
    (source_n: _source_layout's rule; source_c: conservative precursor
    volume source, not /u). source_inlet as in solve_coupled: (u/dx_0)
    q_in,i added on row 0 of family i."""
    n = mesh.n_cells
    G = _group_count(D, n, groups, scatter, precursors, chi_prompt)
    C = len(precursors)
    b = np.zeros(n*(G+C), dtype=complex)
    _fill_source_n(b, G, n, source_n)
    if source_c is not None:
        for k, s in enumerate(_precursor_source_entries(source_c, C, n)):
            b[n*(G+k):n*(G+k+1)] = s
    si = _source_inlet_arg(source_inlet, C)
    if si is not None:
        for k, q in enumerate(si):
            b[n*(G+k)] += u/mesh.cell_widths[0]*q
    x = spsolve(coupled_block_arrays(mesh, D, v, sigma_a, nu_sigma_f, u,
                                     precursors, omega, loop_time_s,
                                     loop_transfer_ratio, scatter, left, right,
                                     gamma_left, gamma_right, groups=G,
                                     chi_prompt=chi_prompt), b)
    phi = [x[g*n:(g+1)*n] for g in range(G)]
    C_ = [x[(G+k)*n:(G+k+1)*n] for k in range(C)]
    return (phi[0] if G == 1 else phi, C_)


# ---------------------------------------------------------------------------
# point sources and Green's functions
# ---------------------------------------------------------------------------
#
# A unit point source density at x0 in neutron group j is the term
# + delta(x - x0) in the group-j balance (1/v_j) dphi_j/dt = D_j phi_j'' + ...
# + Q_j; in a precursor family i it is + delta(x - x0) on the conservative
# precursor row, u C_i' + (lambda_i + i omega) C_i = sum_g beta_ig nu_sf,g
# phi_g + S_i (the source_c row of the FV block). Written as L x = -source
# with every row of L the balance "production minus loss" (the neutron row
# D phi'' + ..., the precursor row -u C' + ...), the Green's function of
# the D form (L G = I delta, the literature's D-form normalization) is
# G_D = -(the msrnoise response to a unit point source density), every
# column; the grad2 form divides each neutron row of L by its D, so
# G_grad2 = G_D diag(D_1, ..., D_G, 1, ..., 1): a neutron-source column j is
# multiplied by D_j at x0, a precursor-source column is unchanged (the
# rule of msrnoise.literature: one group G_grad2 = D G_D, two groups
# G_grad2[i, j] = G_D[i, j] D_j). The expm reference carries the source
# exactly, as a jump of the state at x0: [J_j] = -1 (J = +D phi') for a
# neutron source, [C_i] = +1/u for a precursor source; the FV solves carry
# it as a one-cell box of density 1/dx in one cell (box_source). That box
# is the point source at the cell's node:
# with the 3-point leakage the FV row of the source cell, multiplied by
# dx, reads D (phi_{k+1} - 2 phi_k + phi_{k-1})/dx + ... = -1, the 3-point
# discretization of a unit point source at the cell centre x_c. The FV
# solution therefore converges, at second order and in every cell (the
# source cell included), to the exact point-source Green's function
# G(x_i, x_c) at the cell centres. The exact solution averaged over the
# same box (in x0) and the same cells (in x) is not its counterpart: in
# the source cell it differs from G(x_c, x_c) by E|x - x0|/(2D) = dx/(6D)
# (one group, D form: [D G'] = +1, so the average is G(x_c, x_c) +
# dx/(6D)), a first-order difference. A comparison with the point-source
# closed form therefore takes it at the cell centres.

GREEN_FORMS = ('grad2', 'D')


def _green_form(form) -> str:
    if form not in GREEN_FORMS:
        raise ValueError(f"form must be one of {GREEN_FORMS} (the Green's-function "
                         f'normalization, explicit; got {form!r})')
    return form


def _source_kind(G: int, C: int, group, family) -> tuple[str, int]:
    """('neutron', j) or ('precursor', i) of a point/box source: exactly one
    of group (0..G-1) and family (0..C-1)."""
    if (group is None) == (family is None):
        raise ValueError('give exactly one of group (a neutron source in that '
                         'group) and family (a precursor source in that family)')
    if family is not None:
        if isinstance(family, bool) or int(family) != family or not 0 <= family < C:
            raise ValueError(f'family must be an integer in [0, {C})')
        return 'precursor', int(family)
    if isinstance(group, bool) or int(group) != group or not 0 <= group < G:
        raise ValueError(f'group must be an integer in [0, {G})')
    return 'neutron', int(group)


def cell_index(mesh: Mesh1D, x0: float) -> int:
    """Index of the mesh cell containing x0 in [0, L]: the cell with
    x_left <= x0 < x_right, the edges being the cumulated cell widths
    (0, cumsum(cell_widths)); x0 = L goes to the last cell. A point on an
    interior face goes to the cell on its right only up to the roundoff of
    those cumulated edges: a computed edge can round above or below the
    exact face, and x0 then lands in either neighbour (x0 = H/2 on the
    512-cell PWR slab of SSM 2013:04, H = 365.8 cm, returns 255, the left
    cell). Take the source position as the returned cell's centre,
    mesh.cell_centers[k], not as x0 itself."""
    x0 = float(x0)
    edges = np.concatenate([[0.], np.cumsum(mesh.cell_widths)])
    if not (np.isfinite(x0) and 0. <= x0 <= edges[-1]):
        raise ValueError(f'x0 = {x0!r} must lie in [0, {edges[-1]:g}]')
    return int(min(np.searchsorted(edges, x0, side='right')-1, mesh.n_cells-1))


def box_source(mesh: Mesh1D, cell: int, G: int, C: int, *, group=None,
               family=None, strength: complex = 1.0) -> tuple:
    """A one-cell box source of total strength `strength` (density
    strength/dx in cell `cell`, zero elsewhere): (source_n, source_c) for
    solve_coupled / solve_coupled_arrays. group: a neutron source in that
    group (source_n (G, n), source_c None); family: a precursor source on
    that family's conservative row (source_n None, source_c a list of C
    per-cell arrays)."""
    kind, k = _source_kind(G, C, group, family)
    n = mesh.n_cells
    if isinstance(cell, bool) or int(cell) != cell or not 0 <= cell < n:
        raise ValueError(f'cell must be an integer in [0, {n})')
    dens = complex(strength)/float(mesh.cell_widths[int(cell)])
    if kind == 'neutron':
        q = np.zeros((G, n), dtype=complex)
        q[k, int(cell)] = dens
        return q, None
    sc = [np.zeros(n, dtype=complex) for _ in range(C)]
    sc[k][int(cell)] = dens
    return None, sc


def fv_green_function(mesh: Mesh1D, medium: dict, precursors: list[dict],
                      omega: float, loop_time_s: float | None,
                      loop_transfer_ratio: float, cell: int, *, form: str,
                      group=None, family=None, left: str = 'reflecting',
                      right: str = 'reflecting', gamma_left=None,
                      gamma_right=None) -> dict:
    """Finite-volume Green's function of a one-cell box source (box_source:
    unit strength in `cell`, a neutron source in `group` or a precursor
    source in `family`), as cell averages: {'phi': (G, n) (1-D for one
    group), 'C': [per family]}, G = -response (D form) and, for a neutron
    source in group j with form='grad2', times D_j (see the comment above).
    The one-cell box is the 3-point discretization of a unit point source
    at the cell's centre x_c (see the comment above GREEN_FORMS), so
    the exact counterpart is the point-source Green's function G(x_i, x_c)
    at every cell centre x_i, the source cell included (second order; the
    comparison to use). The exact
    solution averaged over the same box and cells
    (msrnoise.literature.box_cell_average) is not: in the source cell it
    is G(x_c, x_c) + dx/(6D) (one group, D form), a first-order difference
    from this solution. Faces and gamma as in solve_coupled."""
    _green_form(form)
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    kind, k = _source_kind(G, C, group, family)
    sn, sc = box_source(mesh, cell, G, C, group=group, family=family)
    phi, C_ = solve_coupled(mesh, medium, precursors, omega, loop_time_s,
                            loop_transfer_ratio, source_n=sn, source_c=sc,
                            left=left, right=right, gamma_left=gamma_left,
                            gamma_right=gamma_right)
    f = -1.0
    if form == 'grad2' and kind == 'neutron':
        f = -float(p['D'][k])
    phi = np.atleast_2d(np.asarray(phi))*f
    return dict(phi=(phi[0] if G == 1 else phi),
                C=[np.asarray(c)*f for c in C_])


def eliminated_neutron_operator(mesh: Mesh1D, medium: dict, precursors: list[dict],
                                 omega: float = 0.0, loop_time_s: float | None = None,
                                 loop_transfer_ratio: float = 1.0) -> sp.csc_matrix:
    """Exact FV-level Schur complement of the full block w.r.t. the precursor
    rows. Each family's n x n upwind operator T_i is inverted by dense solves,
    never the full neutron/precursor block. Uniform medium and reflecting
    boundaries only (the expm reference shares those restrictions); the
    prompt fission spectrum is the medium's chi_prompt, as in coupled_block."""
    p = _group_arrays(medium)
    if p['u'] == 0:
        raise ValueError('flowing.py requires positive velocity; for u = 0 use msrnoise.uzero, or '
                         'operators.noise_block for the one-group stagnant problem')
    G, C = p['G'], len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    check_precursors(precursors)
    n = mesh.n_cells
    a = _neutron_block(mesh,
                       np.stack([np.full(n, p['D'][g]) for g in range(G)]),
                       np.stack([np.full(n, p['v'][g]) for g in range(G)]),
                       np.stack([np.full(n, p['sigma_a'][g]) for g in range(G)]),
                       np.stack([np.full(n, p['nu_sigma_f'][g]) for g in range(G)]),
                       np.stack([np.full(n, p['chi_prompt'][g]) for g in range(G)]),
                       p['scatter'], betas, G, omega, 'reflecting', 'reflecting',
                       0., 0.).toarray()
    for i in range(C):
        t = precursor_operator(mesh, p['u'], precursors[i]['lambda'], omega,
                               loop_time_s, loop_transfer_ratio).toarray()
        # A_nC[:, i] is (n*G, n) and A_Cn[i, :] is (n, n*G): one precursor
        # field per family, so the T_i solve couples every group at once.
        AnC = np.zeros((n*G, n))
        ACn = np.zeros((n, n*G))
        for g in range(G):
            AnC[g*n:(g+1)*n, :] = -chis[i, g]*precursors[i]['lambda']*np.eye(n)
            ACn[:, g*n:(g+1)*n] = -betas[i, g]*p['nu_sigma_f'][g]*np.eye(n)
        a -= AnC@la.solve(t, ACn)
    return sp.csc_matrix(a)


# ---------------------------------------------------------------------------
# matrix-exponential reference
# ---------------------------------------------------------------------------

def _region_tables(regions: list[dict] | None, length: float, G: int,
                   medium: dict) -> list[tuple]:
    """Validate regions (must tile [0, L]) and return [(x0, x1, params), ...].

    Every region must have the root medium's salt speed u: the state
    (phi, J, C) is carried continuously across region interfaces, which
    enforces continuity of C, whereas the conservative condition at a speed
    jump is continuity of the precursor flux u*C; the FV block also takes a
    single scalar u. Differing speeds therefore raise ValueError (no
    per-region u until a u*C interface and per-cell FV u exist).

    Each region medium carries its own prompt fission spectrum chi_prompt
    (_group_arrays: required for G >= 2, a non-fissile region included;
    there is no per-region default)."""
    if regions is None:
        regions = [dict(x0=0.0, x1=length, medium=medium)]
    u_root = float(medium['u'])
    tabs = []
    x = 0.0
    for r in regions:
        x0, x1 = float(r['x0']), float(r['x1'])
        p = _group_arrays(r['medium'])
        if p['G'] != G:
            raise ValueError('regions must share the same group count')
        if p['u'] != u_root:
            raise ValueError(
                f'region [{x0:g}, {x1:g}] has salt speed u = {p["u"]:g}, the root '
                f'medium u = {u_root:g}: all regions must share one u. The '
                'matrix-exponential reference carries C continuously across '
                'region interfaces, but the conservative condition at a speed '
                'jump is continuity of u*C, and the FV block takes one scalar u')
        if x1 <= x0:
            raise ValueError('regions must be strictly increasing')
        if abs(x0-x) > 1e-12:
            raise ValueError('regions must tile [0, L] without gaps or overlaps')
        tabs.append((x0, x1, p))
        x = x1
    if abs(x-length) > 1e-12:
        raise ValueError('regions must tile [0, L]')
    return tabs


def _a_matrix(p: dict, precursors: list[dict], omega: float,
              betas: np.ndarray, chis: np.ndarray) -> np.ndarray:
    """Constant-coefficient system matrix for the state (phi_g, J_g, C_i).

    phi_g' = J_g/D_g;
    J_g' = (s/v_g + sigma_a,g + outsc_g) phi_g - sum_{h != g} S[g,h] phi_h
           - chi_p,g sum_h (1 - beta_h) nu_sf,h phi_h
           - sum_i lambda_i chi_ig C_i - q_g;
    C_i' = (1/u) sum_g beta_ig nu_sf,g phi_g - (lambda_i + i*omega) C_i/u;
    chi_p = p['chi_prompt'] (the prompt fission spectrum), beta_h =
    sum_i beta_ih. Each prompt-fission entry is written
    -chi_p,g nu_sf,h + chi_p,g beta_h nu_sf,h, so one group (chi_p = 1) is
    the in-group arithmetic bit for bit.
    """
    G = p['G']
    C = len(precursors)
    n = 2*G+C
    if p['u'] <= 0:
        raise ValueError('flowing reference requires positive velocity; for u = 0 use '
                         'msrnoise.uzero, or operators and reference for the one-group '
                         'stagnant problem')
    s = 1j*omega
    a = np.zeros((n, n), dtype=complex)
    chi_p = p['chi_prompt']
    nsf = p['nu_sigma_f']
    births = [float(betas[:, h].sum()) for h in range(G)]
    for g in range(G):
        outsc = float(p['scatter'][:, g].sum()-p['scatter'][g, g])
        a[2*g, 2*g+1] = 1.0/p['D'][g]
        a[2*g+1, 2*g] = (s/p['v'][g]+p['sigma_a'][g]+outsc
                         -chi_p[g]*nsf[g]+chi_p[g]*births[g]*nsf[g])
        for h in range(G):
            if h != g:
                a[2*g+1, 2*h] = (-p['scatter'][g, h]-chi_p[g]*nsf[h]
                                 +chi_p[g]*births[h]*nsf[h])
        for i in range(C):
            a[2*g+1, 2*G+i] = -chis[i, g]*precursors[i]['lambda']
            a[2*G+i, 2*g] = betas[i, g]*p['nu_sigma_f'][g]/p['u']
            a[2*G+i, 2*G+i] = -(precursors[i]['lambda']+s)/p['u']
    return a


def _region_full_matrix(p: dict, precursors: list[dict], omega: float,
                        betas: np.ndarray, chis: np.ndarray, q, sines,
                        qc=None) -> np.ndarray:
    """Full augmented matrix [[A, f], [0, K_aff]] for one region.
    q: length-G uniform source (J_g rows get -q).
    qc: length-C precursor volume source on the conservative row
    u C_i' + (lambda_i + i omega) C_i = ... + qc_i, so the ODE row C_i'
    gets +qc_i/u; None: none.
    sines: list of (g, q0, kappa); adds q0 sin(kappa x) to the J_g row via the
    companion states (sin, cos)."""
    a = _a_matrix(p, precursors, omega, betas, chis)
    G = p['G']
    n = a.shape[0]
    ns = 1+2*len(sines)
    M = np.zeros((n+ns, n+ns), dtype=complex)
    M[:n, :n] = a
    if q is not None:
        for g in range(G):
            M[2*g+1, n] = -q[g]
    if qc is not None:
        for i in range(len(precursors)):
            M[2*G+i, n] = qc[i]/p['u']
    for k, (g, q0, kappa) in enumerate(sines):
        M[2*g+1, n+1+2*k] = -q0
        M[n+1+2*k, n+2+2*k] = kappa
        M[n+2+2*k, n+1+2*k] = -kappa
    return M


def _affinite_state(sines) -> np.ndarray:
    """Affine state at x = 0: [1, sin(0), cos(0), sin(0), cos(0), ...]."""
    return np.array([1.0]+[v for _ in sines for v in (0.0, 1.0)], dtype=complex)


def _scaled(p: dict, scale) -> dict:
    """Region params with sigma_a multiplied by scale (scalar or per-group)."""
    if scale is None:
        return p
    return dict(p, sigma_a=p['sigma_a']*scale)


def _require_fission(regions) -> None:
    """A critical fundamental mode needs a fission source somewhere: raise
    ValueError when nu_sigma_f is zero in every region and group."""
    if not any(np.any(p['nu_sigma_f'] > 0) for _, _, p in regions):
        raise ValueError('nu_sigma_f is zero in every region and group: there '
                         'is no fission source, so no critical fundamental '
                         'mode exists')


def _absorbing_groups(p_root: dict, regions) -> np.ndarray:
    """Groups the criticality scale acts on: those with sigma_a > 0 in some
    region (a group that absorbs nowhere stays at sigma_a = 0 under any
    scale). The scale multiplies every region's sigma_a and is read off the
    root medium's sigma_a, so a group that absorbs anywhere must absorb in
    the root medium (else ValueError: pass the fuel as the root medium), and
    some group must absorb."""
    absorbs = np.zeros(p_root['G'], dtype=bool)
    for _, _, p in regions:
        absorbs |= p['sigma_a'] > 0
    if not np.any(absorbs):
        raise ValueError('sigma_a is zero in every region and group: the '
                         'criticality scale, which multiplies sigma_a, has '
                         'nothing to act on')
    bad = absorbs & ~(p_root['sigma_a'] > 0)
    if np.any(bad):
        raise ValueError(f'group {int(np.flatnonzero(bad)[0])} absorbs '
                         '(sigma_a > 0) in some region but not in the root '
                         'medium: the criticality scale is read off the root '
                         "medium's sigma_a; pass a root medium (e.g. the fuel) "
                         'with sigma_a > 0 in every absorbing group')
    return absorbs


def _sigma_scale(sigma_vec: np.ndarray, p_root: dict,
                 absorbs: np.ndarray) -> np.ndarray:
    """Per-group factor that maps the root medium's sigma_a to sigma_vec and
    multiplies every region's sigma_a: sigma_vec/sigma_a,root in an
    absorbing group, 1 in a group that absorbs nowhere (sigma_vec must be 0
    there, else ValueError)."""
    if np.any(sigma_vec[~absorbs] != 0):
        raise ValueError('sigma_a must be 0 in a group that absorbs (sigma_a > 0) '
                         'in no region')
    scale = np.ones(sigma_vec.shape)
    scale[absorbs] = sigma_vec[absorbs]/p_root['sigma_a'][absorbs]
    return scale


def _composite(regions, precursors, omega, betas, chis, q_list, sines,
               scale: float | np.ndarray = 1.0, qc_list=None) -> np.ndarray:
    """Composite transition T with T @ [y0; aff0] = [yL; affL].
    scale multiplies every region's sigma_a (criticality scan). qc_list:
    per region, the uniform conservative precursor source (length C) or
    None (_region_full_matrix)."""
    T = None
    for idx, (x0, x1, p) in enumerate(regions):
        M = _region_full_matrix(_scaled(p, scale), precursors, omega, betas, chis,
                                None if q_list is None else q_list[idx], sines,
                                **({} if qc_list is None else {'qc': qc_list[idx]}))
        T = la.expm(M*(x1-x0)) if T is None else la.expm(M*(x1-x0))@T
    assert T is not None
    return T


def _face_component(bc: tuple[str, str], g: int) -> tuple[int, int]:
    """State indices fixed to zero at the left and right faces for group g:
    J_g (2g + 1) on a reflecting face, phi_g (2g) on a zero_flux face."""
    return (2*g+1 if bc[0] == 'reflecting' else 2*g,
            2*g+1 if bc[1] == 'reflecting' else 2*g)


def _boundary_system(T: np.ndarray, aff_vec: np.ndarray, n: int, G: int,
                     precursors: list[dict], omega: float, loop_time_s,
                     return_fraction,
                     bc: tuple[str, str] = _REFLECTING) -> tuple[np.ndarray, np.ndarray]:
    """M c = mv for the free initial state c = y(0); rows: J_g(0)=0, J_g(L)=0
    (reflecting faces; phi_g(0) = 0, phi_g(L) = 0 on a zero_flux face, bc =
    (left, right)), C_i(0) - H_i C_i(L) = 0. loop_time_s=None gives H_i = 0
    (open inlet), matching transport.precursor_operator. aff_vec: full fixed
    affine part of z0."""
    C = len(precursors)
    e_c = T[:n, :n]
    e_f = T@aff_vec
    m = np.zeros((n, n), dtype=complex)
    mv = np.zeros(n, dtype=complex)
    for g in range(G):
        k0, kL = _face_component(bc, g)
        m[2*g, k0] = 1.0
        m[2*g+1] = e_c[kL]
        mv[2*g+1] = -e_f[kL]
    for i, p in enumerate(precursors):
        h = 0. if loop_time_s is None else loop_transfer(
            omega, p['lambda'], loop_time_s, return_fraction)
        m[2*G+i] = -h*e_c[2*G+i]
        m[2*G+i, 2*G+i] += 1.0
        mv[2*G+i] = h*e_f[2*G+i]
    return m, mv


def _cell_matrices(regions, cell_left, cell_right, precursors, omega, betas, chis,
                   q_list, sines, scale: float | np.ndarray = 1.0,
                   q_cell=None, qc_list=None, qc_cell=None) -> list[np.ndarray]:
    """Full augmented matrix per cell; cells must align with region boundaries.
    q_cell (G, n) overrides q_list with a per-cell source when given. The
    precursor source likewise: qc_cell (C, n) per cell, else qc_list (per
    region, length C), else none."""
    out = []
    for i, (x_a, x_b) in enumerate(zip(cell_left, cell_right)):
        for idx, (x0, x1, p) in enumerate(regions):
            if x_a >= x0-1e-9 and x_b <= x1+1e-9:
                qc = q_cell[:, i] if q_cell is not None \
                    else (None if q_list is None else q_list[idx])
                qp = qc_cell[:, i] if qc_cell is not None \
                    else (None if qc_list is None else qc_list[idx])
                out.append(_region_full_matrix(_scaled(p, scale), precursors, omega,
                                               betas, chis, qc, sines,
                                               **({} if qp is None else {'qc': qp})))
                break
        else:
            raise ValueError('mesh cells must align with region boundaries')
    return out


def _cell_averages(M_list, z0: np.ndarray, mesh: Mesh1D, comps: list[int]) -> list[np.ndarray]:
    """Exact cell averages of state components `comps` of z(x) with
    z' = M z, M piecewise constant per cell. The state is advanced cell by
    cell; each cell integrates from its own left-edge state."""
    n = z0.shape[0]
    out: list[list] = [[] for _ in comps]
    z = z0
    for M, dx in zip(M_list, mesh.cell_widths):
        for k, i in enumerate(comps):
            F = np.zeros((n+1, n+1), dtype=complex)
            F[:n, :n] = M
            F[n, i] = 1.
            zi = np.zeros(n+1, dtype=complex)
            zi[:n] = z
            out[k].append((la.expm(F*dx)@zi)[n]/dx)
        z = la.expm(M*dx)@z
    return [np.asarray(v) for v in out]


def _nu_sigma_f_per_cell(regions, mesh: Mesh1D, G: int) -> np.ndarray:
    """Per-cell nu_sigma_f, shape (G, n). Cells must lie inside one region."""
    n = mesh.n_cells
    out = np.empty((G, n), dtype=float)
    left = mesh.cell_centers-mesh.cell_widths/2
    right = left+mesh.cell_widths
    for i, (xa, xb) in enumerate(zip(left, right)):
        for x0, x1, p in regions:
            if xa >= x0-1e-9 and xb <= x1+1e-9:
                out[:, i] = p['nu_sigma_f']
                break
        else:
            raise ValueError('mesh cells must align with region boundaries')
    return out


def _production_integral(phi_groups, nsf: np.ndarray, widths: np.ndarray):
    """∫ nu_sigma_f(x) phi dx (unit transverse area) over groups and cells."""
    tot = 0.+0j
    for g, flux in enumerate(phi_groups):
        tot += np.sum(np.asarray(flux)*nsf[g]*widths)
    return tot


def _state_at(regions, x: float, z0: np.ndarray, precursors, omega, betas, chis,
              q_list, sines, scale: float | np.ndarray = 1.0) -> np.ndarray:
    z = z0.copy()
    for idx, (x0, x1, p) in enumerate(regions):
        if x <= x0+1e-12:
            break
        M = _region_full_matrix(_scaled(p, scale), precursors, omega, betas, chis,
                                None if q_list is None else q_list[idx], sines)
        z = la.expm(M*(min(x, x1)-x0))@z
    return z


# A supplied sigma_a is critical only if det(M) of the steady boundary system
# changes sign when every group's sigma_a is scaled by f in
# [1 - _CRIT_RTOL, 1 + _CRIT_RTOL]: some criticality root (det(M) = 0, the
# root definition critical_sigma_a scans) lies within a relative _CRIT_RTOL
# of sigma_a along the common-scale direction. The sign of det is
# conditioning-independent: s_min/s_max of M also falls with the expm spread
# ~exp(kappa*L), so a fixed singular-value threshold accepts sigma_a that
# are percents off critical on long slabs. Measured on the shipped media
# (open inlet, 8 s loop r = 0.9, 20 s loop r = 1), the det sign about a
# critical_sigma_a root brackets it at relative offsets of +-1e-10 for 1-G
# up to L = 500 cm and for 2-G (the 0.3.0 medium) up to L = 90 cm;
# for 2-G at L = 108 cm the +-1e-10 bracket fails for two inlets (8 s,
# 20 s loops), at 126-144 cm +-1e-9 fails for some (20 s loop; open inlet
# at 126 cm) and at 144 cm +-1e-8 for the open inlet (a bracket is a
# roundoff sample: a smaller offset can hold where a larger one fails); at
# L = 162 cm +-1e-7 fails for every inlet and +-1e-6 for the 8 s and 20 s
# loops, +-1e-5 holds. All stay inside _CRIT_RTOL to 162 cm (at 180 cm,
# beyond the determinacy limit, the open inlet fails +-1e-5 too); the
# nearest other root (next spatial mode, D*(pi/L)**2/sigma_a relative in
# 1-G, ~6e-3 at L = 400 cm) lies far outside it. The det sign says nothing
# about how well the null VECTOR is determined; that is _NULL_TOL's job.
# Nor does a det-sign bracket of a root bound the exact root: near the
# resolvable length the single-shooting det's computed zero is biased (see
# the comment above _MS_ROOT_RTOL, where the references locate the root
# on the multiple-shooting det instead).
_CRIT_RTOL = 1e-5

# Steady null-state determinacy (a-posteriori). The references build the null
# state by single shooting: the null vector y(0) of the boundary system m of
# the composite transition over the whole slab, then a cell-by-cell march
# z_{k+1} = expm(M*dx)*z_k for the cell averages. Both steps amplify roundoff
# by up to the transition growth ~exp(kappa*L) (kappa: the fastest spatial
# rate of the transient modes), the march once per cell, so on long
# multi-group slabs the returned flux shape can be wrong while it still
# looks positive. The check solves the SAME steady system again by multiple
# shooting (_ms_null_states: region r is cut into segments of at most
# min(_MS_SEG, _MS_GROWTH/rate_r) cm, rate_r = max|Re eig(A_r)| the fastest
# spatial rate, so no segment transition grows roundoff by more than
# exp(_MS_GROWTH) ~ 400 however long or stiff the slab; states between nodes
# are propagated at most one segment and cell integrals span at most
# 2*_MS_GROWTH e-folds) and compares the flux shapes PER GROUP
# (_shape_discrepancy): each solve is scaled by one common factor, its
# value at the entry of the largest single-shooting |flux| over all groups
# (which removes the arbitrary scale and phase and keeps the groups'
# relative levels), each group's largest difference is taken relative to
# that group's own largest multiple-shooting |flux|, and the worst group
# counts. The compared values are the returned cell averages, at cells
# about _MS_SEG cm apart and always the first and the last (static and
# harmonic references, _cell_average_error), or the probe states the
# positivity test judges (critical_sigma_a, _null_state_error). An
# estimated error above _NULL_TOL is refused as numerically undetermined,
# so a returned state's measured per-group error stays below _NULL_TOL
# (measured against the extended-precision references below, not
# guaranteed), consistent with the per-group harmonic check below and the
# case workflow's per-group check. With one maximum over all groups
# a group far below the others was held only to the
# others' accuracy (for
# 1-G and for the group holding the maximum the two definitions agree up
# to a factor 1 + O(error)): on the 0.3.0 sets below that definition
# accepts a thermal flux at 1 % of the fast one wrong by 1.29e-2 of its
# own maximum (stiff set, D_th 0.3 cm, L = 10 cm: estimate 8.9e-4) and 5
# states of the validation sets with per-group errors of 1.1e-3 to 1.6e-3
# (22 in the stiff set, up to 5.7e-2). This is the error of the state
# actually computed, march included, not a conditioning bound. What the
# segmentation guarantees is bounded roundoff growth inside the check's own
# solve, not an exact multiple-shooting null vector: that vector is only as
# well determined as the null space of the multiple-shooting system itself
# (the separation of the critical mode from the next one, the physical
# problem's conditioning), and the estimate's reliability is measured against
# extended-precision references (below), not proven. With a fixed 10 cm
# segment a stiff medium broke the check: thermal D = 0.03 cm (rate ~10 /cm)
# grew roundoff past 1/eps inside one segment (and L <= 10 cm made both
# solves the same transition), so both carried the same growing-mode spike,
# their normalized shapes agreed and a flux spike of 1e4-1e8 was accepted.
# The march error grows with the cell count (shipped 2-G, L = 166 cm, open
# inlet, at the double nearest the exact root: 1.5e-5, 4.7e-6 and 1.6e-4
# at 30, 120 and 480 cells, roundoff samples, beside a null-vector error of
# ~2e-4) and no estimate built from m alone can see it.
# The estimate is _NULL_EST_FACTOR = 1.25 times the discrepancy. Validated
# against an independent decimal single-shooting truth (70 digits, no
# msrnoise numerics) on
# the 0.3.0 sets (the pre-0.3.0 record's lengths mapped by the ratio of the
# flux spatial rates): the shipped 2-G material (L = 108-216 cm), two
# 6-family 2-G sets with chi, two two-zone sets (one with a stiffer zone,
# L = 66-199 cm), a fuel/reflector set (L = 92-275 cm), a no-precursor set
# and 1-G (L = 100-1000 cm), each with an open inlet, an 8 s loop r = 0.9 and
# 20 s loops r = 1 and 0.9, on 40 and 400 cells (shipped also 120), both
# normalized as the estimate is (at the largest returned |flux|). At the
# double nearest the exact root the estimate is 1.16-1.44 x the true
# per-group error of the returned cell averages (248 2-G states with a true
# error of 1e-6 to 1e-2; 202 of them 1.245-1.255), always above it: no state
# above 1e-3 is accepted and no accurate one refused outside the 1.25 margin.
# At the scan root the truth also carries the scan root's offset from the
# exact root, up to 6e-6 relative for the roots the scan returns near the
# resolvable length, where the det sign is roundoff. A check at the scan
# root itself (as for a supplied
# sigma_a) cannot see it: estimate / true 0.89-1.82 (243 states),
# the scan's probe-point estimate 0.91-3.12 of its probe states' per-group
# error (210 states); at the truth's own largest |flux| 0.70-1.82, at unit
# fission production (as the references return them) 0.76-2.87. Decisions at
# the scan root against that truth: no state with a per-group error above
# 1e-3 accepted (327 accepted, the largest error 7.8e-4, or 7.4e-4 at unit
# production; the all-group definition accepts 5 above it); 3 accurate states
# refused, 7.9e-4 to 8.5e-4 at the estimate's normalization, one of them
# (7.9e-4: the second 6-family set, 180 cm, 20 s loop r = 1, 40 cells)
# outside the 1.25 margin. The
# default path's root-aware check (see the comment above _MS_ROOT_RTOL),
# against the same truth and decisions: estimate / true 1.20-1.37 at the
# roots the scan returns (191 states; at unit production 0.78-2.46), 1.16-
# 1.37 at every judged fundamental within sigma_a*(1 -+ _CRIT_RTOL) of its
# root (234); no state above 1e-3 accepted (321 on the default path, the
# largest error 7.7e-4, or 7.4e-4 at unit production); 2 accurate states
# refused, 8.3e-4 and 8.5e-4, inside the margin; the 39 judged roots 1.1e-5
# to 8.5e-5 off (all refused by the scan, and by the check at the scan root
# too) are refused as not confirmed. The same on the OpenBLAS Haswell kernel.
# 1-G errors stay at the 1e-13..1e-11 level of the scan's root tolerance
# (both numbers are roundoff there). The old bound eps*s_max/(s_2nd - s_min) is
# 1.1-39x the true (all-group) error on the shipped material (40 cells),
# 1.8-339x on the 6-family and two-zone sets and 3.1-5.0x without precursors.
# Stiff short slabs (2-G, thermal D 0.03-0.3 cm and Sigma_a ~3.1 /cm,
# L = 2-30 cm, 20 cells, open inlet, with and without a precursor family,
# thermal nu_sigma_f 0, 1e-8 and 1e-4; 250-digit decimal truth, 264 states):
# estimate / true per-group error 1.25 for the cell averages (30 states with
# a true error of 1e-6 to 1e-2; 1.14-1.25 at the truth's pivot, 1.15-1.26 at
# unit production) and for the scan's probe states (52); 78 states accepted,
# the largest error 7.0e-4, every one above 1e-3 refused (the all-group
# definition accepts 22 of those); the scan returns a root for 79, always the
# fundamental. Shipped 2-G at the critical_sigma_a scan root (the default
# path; the same decisions before and with the root-aware check), 40, 120
# and 400 cells: every inlet resolved to L = 168 cm (estimate <= 9.3e-4);
# at 169 and 171 cm the decision follows each state's own error:
# at 40 cells 6 of the 8 inlet/length pairs accepted (the scan refuses the
# 20 s r = 1 roots, probe-state errors 8.5e-4 and 8.2e-4 inside the margin,
# whose 40-cell states are accurate to 5.5e-4 and 6.8e-4); at 120 and 400
# cells also the open inlet at 171 cm (120 cells, 8.5e-4) and the 8 s r = 0.9
# loop at 169 and 171 cm (400 cells, 2.0e-3 and 1.8e-3) are refused; refused
# from 173 cm for every inlet and mesh.
# Near the tolerance the decision depends on the last bits of sigma_a: at the
# double nearest the exact root, 40 cells, 12 of the 16 pairs at 168, 169,
# 171 and 173 cm are accepted (171 cm 8 s r = 0.9 and 173 cm 8 s and 20 s
# r = 0.9 are refused at per-group errors of 8.2e-4 to 9.2e-4). At 198-216 cm
# 21-79 of 121 supplied near-root sigma_a values fail the criticality check
# (det sign) and the rest this one. _NULL_TOL = 1e-3 is an order of magnitude
# below the case rtol (2e-2) and below the 2-G FV error (~5.6e-3 at
# L = 100 cm) the reference verifies. Cost: one
# sparse LU of the block system (n*(segments + 1) unknowns, segments ~
# L/_MS_SEG unless the medium is stiff) and ~(1 + G) small expms per
# compared cell or point; deterministic (fixed start vector, SuperLU, no
# random numbers). A layout of more than _MS_MAX_SEGS segments, or an
# exactly singular system (no LU) above _MS_DENSE_MAX unknowns for the
# dense SVD fallback, is not attempted: the estimate is then inf (refused).
#
# Harmonic response determinacy (harmonic_reference_cell_averages,
# _harmonic_error). The dynamic solve is single shooting too: the forced
# boundary system over the composite transition of [[A_omega, B], [0, A_0]]
# (B: the delta_sigma_a forcing by the steady state), then the cell-by-cell
# march. Its rate max|Re eig(A_omega)| grows with omega (the thermal
# diffusion rate ~sqrt(omega/(2 v D)) once omega/v exceeds Sigma; on the
# shipped 0.3.0 medium only above ~1e4 rad/s, its rate is 0.166 /cm from 0 to
# 1e3 rad/s), so the response degrades with omega at fixed L. The check
# solves the same steady-plus-dynamic problem by multiple shooting (steady
# null state at the nodes, normalized to a unit fission production integral,
# forcing the dynamic node states; segments as above for the faster of
# A_omega and A_0) and compares the returned cell averages at the
# _sampled_cells, PER GROUP (each group's discrepancy over that group's own
# response maximum, worst group): on the shipped 0.3.0 material the thermal
# response is ~2x below the fast one (0.46 at 1e3 rad/s), and a common
# denominator accepts 3 responses of the validation set below that the
# per-group check refuses (true per-group errors 1.0e-3 to 1.5e-3). The
# estimate is _NULL_EST_FACTOR times the discrepancy, refused above
# _NULL_TOL. Validated against a 70-digit decimal single-shooting truth
# (independent of msrnoise numerics), 66
# configurations x 1-8 frequencies in 0.1-1e3 rad/s on the 0.3.0 sets
# (lengths mapped as above): shipped 2-G L = 36-173 cm (40, 120, 400, 512
# cells), the 6-family, second 6-family, no-precursor, two-zone, stiff-zone
# and reflector sets at 99-144 cm, 1-G 300-1000 cm, and the stiff short slabs
# above. At the double nearest the exact root the estimate is 1.250 x the
# true per-group error (143 responses with a true error of 1e-6 to 1e-2) and
# no response with a true error above 1e-3 is accepted. At the scan root the
# truth also carries the scan root's offset from the exact root (up to
# 2.5e-6 relative in this set), which moves the response at 0.1-10 rad/s by
# up to ~1e-2. A check at the scan root itself (as for
# a supplied sigma_a) cannot see it: estimate / true 0.095-4.7 (151
# responses), and 4 of the 398 accepted responses have a true per-group
# error of 1.2e-3 to 2.3e-3 (L = 132-166 cm, 0.1-10 rad/s; a reported
# finding; on the Haswell kernel 2 of 400, 1.3e-3 and
# 1.8e-3); 3 of 1e-3 or less refused (6.5e-4 to 9.3e-4). The root-aware
# check (the default path, and run_case's sweep, which passes the static
# reference's root_bracket): estimate / true 1.250-1.252 (151 responses;
# Haswell 145), no response above 1e-3 accepted (393, the largest error
# 7.9e-4; Haswell 397, 6.9e-4), 4 refused at 8.0e-4 to 9.5e-4 (Haswell 3,
# 9.1e-4 to 9.9e-4), inside the margin. The limit tracks
# max|Re eig(A_omega)|*L ~ 25-27 at 40 cells (measured on the 41-point case
# grid, no truth): every length
# accepted up to (shipped 2-G, 40 cells, 5 cm steps) 150-165 cm at every
# omega of the grid, set by the steady check or the scan near 165-170 cm (400
# cells: 144-162 cm; the same ranges with the root-aware check, single
# frequencies moving, since each limit follows its own states' errors:
# native, 21 of the 123 entries at 40 cells by up to 15 cm and 12 of the 41
# at 400 cells by that column's one 18 cm grid step; Haswell, 12 of 123 by
# 5 cm and 8 of 41 by 18 cm); 1-G, 40 cells:
# 1000 cm (the longest tested) to
# 316 rad/s, 850-900 at 398, 750-800 at 501, 650 at 631 and 500-550 cm at
# 1e3 rad/s. The shipped cases (L = 100 cm) sit at estimates <= 1.4e-7
# (2-G; root-aware, the scan root 2.3e-11 from the multiple-shooting root;
# 1.3e-7 with the check at the scan root itself).
# Cost per call: one more steady and one dynamic sparse multiple-shooting
# solve, ~2-4 % of a case workflow's harmonic sweep. Decisions are
# deterministic at a fixed OpenBLAS thread count; between 1 and more threads
# the returned response itself differs in its last bits (the dynamic solve),
# and so can a near-tolerance decision.
_NULL_TOL = 1e-3
_MS_SEG = 10.0
_MS_GROWTH = 6.0
_MS_MAX_SEGS = 20000
_MS_DENSE_MAX = 1024
_NULL_EST_FACTOR = 1.25


def _probe_x(length: float) -> np.ndarray:
    """The 401-point probe grid of _probe_states and _fundamental_sign."""
    return np.linspace(1e-12, length-1e-12, 401)


def _interior(bc: tuple[str, str]) -> slice:
    """Probe rows (of the 401-point grid) whose flux sign the positivity
    tests judge: every probe, less the one 1e-12 cm from a zero_flux face,
    where the flux is pinned to zero and its computed sign is roundoff. That
    face is judged by its outward slope instead (_face_slopes)."""
    return slice(1 if bc[0] == 'zero_flux' else 0,
                 -1 if bc[1] == 'zero_flux' else None)


def _face_slopes(st: np.ndarray, bc: tuple[str, str], G: int) -> np.ndarray:
    """Outward slopes at the zero_flux faces of oriented probe states st
    (401, 2G+C): J_g at the left-face probe and -J_g at the right-face probe
    (J = +D phi'), every group; positive for a flux that rises from zero
    into the slab (the fundamental). Empty without a zero_flux face."""
    out = []
    if bc[0] == 'zero_flux':
        out += [st[0, 2*g+1] for g in range(G)]
    if bc[1] == 'zero_flux':
        out += [-st[-1, 2*g+1] for g in range(G)]
    return np.asarray(out, dtype=float)


def _probe_states(regions, z0: np.ndarray, precursors, omega, betas, chis,
                  q_list, sines, length: float,
                  scale: float | np.ndarray = 1.0) -> np.ndarray:
    """Re of the full state z(x) on a fine 401-point probe grid: (401, z0.size)."""
    probe = _probe_x(length)
    return np.array([np.real(_state_at(regions, x, z0, precursors, omega, betas,
                                       chis, q_list, sines, scale))
                     for x in probe])


def _fundamental_sign(regions, coef: np.ndarray, precursors, betas, chis,
                      length: float, G: int,
                      scale: float | np.ndarray = 1.0,
                      bc: tuple[str, str] = _REFLECTING) -> tuple[float, bool]:
    """Orientation and positivity of the steady null state with y(0) = coef.

    sign = -1 when the fast-group flux dips below zero on the probe grid (the
    orientation rule of the reference), else +1. positive is True only if the
    oriented state is a positive fundamental mode over the WHOLE profile:
    Re(phi_g) > 0 for every group g on the grid. A higher energy mode can
    have a positive fast flux and a negative thermal flux; a fast-only check
    accepts it. The precursors are not tested: their sign follows from the
    flux (see the comment in the body). On a zero_flux face the flux is
    zero, so the probe 1e-12 cm from it is not judged (neither for the
    orientation nor for positivity: _interior) and the face's outward slope
    is required instead: J_g(0) > 0 at a left and J_g(L) < 0 at a right
    zero_flux face for every group (_face_slopes; the fundamental rises from
    zero into the slab in every group)."""
    z0 = np.concatenate([coef, _affinite_state([])])
    st = _probe_states(regions, z0, precursors, 0., betas, chis, None, [],
                       length, scale=scale)
    inner = _interior(bc)
    sign = -1.0 if st[inner, 0].min() < 0 else 1.0
    st = sign*st
    positive = bool(st[inner, [2*g for g in range(G)]].min() > 0)
    slopes = _face_slopes(st, bc, G)
    if slopes.size:
        positive = positive and bool(slopes.min() > 0)
    # No precursor sign test. C_i' = (sum_g beta_ig*nu_sf_g*phi_g
    # - lambda_i*C_i)/u with beta_ig >= 0, nu_sf_g >= 0 (zero in a
    # non-fissile region: no precursor source there) and lambda_i > 0, and
    # C_i(0) = H_i*C_i(L) with 0 <= H_i = r*exp(-lambda_i*tau) <= 1 (H_i = 0
    # for an open inlet). Integrating along the flow,
    # C_i(L) = C_i(0)*exp(-lambda_i*L/u) + P_i with P_i >= 0 for a positive
    # flux, so C_i(0) = H_i*P_i/(1 - H_i*exp(-lambda_i*L/u)) >= 0 and
    # C_i(x) >= 0 everywhere: a positive flux implies C_i >= 0 analytically
    # (a zero-beta family has C_i == 0 exactly). A precursor test adds no
    # physics; it only judges roundoff. That roundoff is not small: at an
    # open inlet C_i(0) = 0 is pinned by the boundary condition, and the
    # computed value there scales with the null-vector conditioning, which
    # grows with the slab length on near-degenerate multi-group systems, so
    # any fixed relative tolerance eventually rejects the true fundamental
    # (the shipped 0.3.0 2-G material with an open inlet at L = 90, 108 and
    # 144-180 cm for a sign rule with a margin of -1e-8; the computed sign is
    # roundoff, so not at every length). Higher
    # spatial and energy modes are rejected by the strict all-group flux test
    # above: they have O(1) negative flux lobes. Whether the null state is
    # resolved at all is judged by the determinacy check (_NULL_TOL), which
    # the callers apply before acting on `positive`.
    return sign, positive


def _steady_system(regions, precursors, betas, chis, G: int, loop_time_s,
                   return_fraction: float,
                   scale: float | np.ndarray,
                   bc: tuple[str, str] = _REFLECTING) -> tuple[np.ndarray, np.ndarray]:
    """Steady (omega = 0) boundary system (m, mv) for the free initial state,
    every region's sigma_a multiplied by scale (scalar or per group); faces
    bc = (left, right) (_boundary_system)."""
    T = _composite(regions, precursors, 0., betas, chis, None, [], scale=scale)
    n = 2*G+len(precursors)
    aff_vec = np.zeros(T.shape[0], dtype=complex)
    aff_vec[n] = 1.
    return _boundary_system(T, aff_vec, n, G, precursors, 0., loop_time_s,
                            return_fraction, **_bckw(bc))


def _require_critical(regions, precursors, betas, chis, G: int, loop_time_s,
                      return_fraction: float, scale: np.ndarray,
                      supplied: bool = True,
                      bc: tuple[str, str] = _REFLECTING) -> None:
    """Raise ValueError unless the steady system at sigma_a*scale is critical
    to a relative _CRIT_RTOL: det(m) must change sign (or vanish) between the
    common factors 1 - _CRIT_RTOL and 1 + _CRIT_RTOL applied to scale. A
    non-critical sigma_a has no steady state; without this check its
    smallest singular vector would be returned, normalized, as if it were
    one. A root of even multiplicity (two modes critical at one sigma_a)
    shows no sign change and is rejected; critical_sigma_a's sign-change
    scan cannot return such a root either. supplied=False marks the default
    path (sigma_a from the caller's own critical_sigma_a scan), where the
    failure means the scan root is not resolvable, not a caller error."""
    signs = []
    for f in (1.-_CRIT_RTOL, 1.+_CRIT_RTOL):
        m, _ = _steady_system(regions, precursors, betas, chis, G, loop_time_s,
                              return_fraction, scale*f, **_bckw(bc))
        signs.append(float(np.real(np.linalg.slogdet(m)[0])))
    if signs[0]*signs[1] <= 0.:
        return
    if supplied:
        raise ValueError(
            'sigma_a is not critical: det of the steady boundary system has '
            f'no sign change for sigma_a*(1 +- {_CRIT_RTOL:.0e}); omit sigma_a '
            'or pass a critical_sigma_a result')
    raise ValueError(
        'the critical_sigma_a root fails the criticality check: det of the '
        'steady boundary system has no sign change for '
        f'sigma_a*(1 +- {_CRIT_RTOL:.0e}) about the scan root: the det sign '
        'is roundoff-dominated there, or a second root (the next mode) lies '
        'within that window, so the root is not resolvable at this slab '
        'length (beyond the numerically resolvable length for this '
        'material)')


def _steady_null_coefficients(m: np.ndarray) -> np.ndarray:
    """Null vector (smallest right singular vector) y(0) of the steady
    boundary system m. Call _require_critical first: m is singular only at a
    critical sigma_a. Whether the state it starts is resolved is checked
    afterwards on the computed states (_require_determined)."""
    _, _, vh = la.svd(m, full_matrices=False)
    return vh[-1, :]


def _growth_rate(a: np.ndarray) -> float:
    """Fastest spatial rate max|Re eig(a)| (1/cm) of z' = a*z: across a
    length h a mode grows (or decays) by up to exp(rate*h), and single
    shooting amplifies roundoff by that factor."""
    return float(np.abs(np.linalg.eigvals(a).real).max())


def _ms_layout(regions, rates, refine: int = 1) -> tuple[list, list] | None:
    """Multiple-shooting segments. Region r is cut into k equal segments of
    length h_r <= min(_MS_SEG, _MS_GROWTH/rate_r), so no segment spans more
    than _MS_GROWTH e-folds of its fastest mode (at least two segments
    whenever the region itself spans more). refine > 1 cuts each of those
    segments into `refine` equal parts (a second, different layout of the
    same system, whose roundoff differs). Returns (segs, hs): segs one
    (region, node x) per segment, hs the per-region segment length; None
    when a rate is not finite or more than _MS_MAX_SEGS segments would be
    needed (the check then cannot be made; such a medium spans over
    _MS_MAX_SEGS*_MS_GROWTH e-folds)."""
    segs: list = []
    hs: list = []
    for r, (x0, x1, _) in enumerate(regions):
        if not np.isfinite(rates[r]):
            return None
        cap = _MS_SEG if rates[r]*_MS_SEG <= _MS_GROWTH else _MS_GROWTH/rates[r]
        k = refine*max(1, int(np.ceil((x1-x0)/cap)))
        if len(segs)+k > _MS_MAX_SEGS:
            return None
        h = (x1-x0)/k
        segs += [(r, x0+j*h) for j in range(k)]
        hs.append(h)
    return segs, hs


def _ms_steady_system(regions, precursors, betas, chis, G: int, loop_time_s,
                      return_fraction: float, scale, rates=None,
                      refine: int = 1,
                      bc: tuple[str, str] = _REFLECTING) -> dict:
    """The sparse multiple-shooting steady system (_ms_layout; rates per
    region, default the steady matrices' _growth_rate). The unknowns are the
    states at the segment nodes, the rows the boundary conditions of
    _boundary_system (J_g(0) = 0, J_g(L) = 0, or phi_g on a zero_flux face of
    bc; C_i(0) - H_i*C_i(L) = 0) and the transitions y_{j+1} =
    expm(A_r*h_r)*y_j (one expm per region). Returns dict(amat, rates, segs,
    hs, trans, big); segs, hs, trans and big are None when _ms_layout gives
    up. refine: see _ms_layout."""
    n = 2*G+len(precursors)
    amat = [_a_matrix(_scaled(p, scale), precursors, 0., betas, chis)
            for _, _, p in regions]
    if rates is None:
        rates = [_growth_rate(a) for a in amat]
    out = dict(amat=amat, rates=rates, segs=None, hs=None, trans=None, big=None)
    layout = _ms_layout(regions, rates, refine)
    if layout is None:
        return out
    segs, hs = layout
    trans = [la.expm(amat[r]*hs[r]) for r in range(len(regions))]
    ns = len(segs)
    nn = ns+1
    rows: list = []
    cols: list = []
    vals: list = []
    for g in range(G):
        k0, kL = _face_component(bc, g)
        rows += [g, G+g]
        cols += [k0, (nn-1)*n+kL]
        vals += [1., 1.]
    for i, p in enumerate(precursors):
        hl = 0. if loop_time_s is None else loop_transfer(
            0., p['lambda'], loop_time_s, return_fraction)
        rows += [2*G+i, 2*G+i]
        cols += [2*G+i, (nn-1)*n+2*G+i]
        vals += [1., -hl]
    big = _ms_matrix(rows, cols, vals, [trans[s[0]] for s in segs], n, nn)
    out.update(segs=segs, hs=hs, trans=trans, big=big)
    return out


def _ms_steady_nodes(regions, precursors, betas, chis, G: int, loop_time_s,
                     return_fraction: float, scale, rates=None,
                     info: dict | None = None, refine: int = 1,
                     bc: tuple[str, str] = _REFLECTING) -> dict:
    """Steady null state at the multiple-shooting nodes of the sparse
    system of _ms_steady_system (rates, refine: see there): its smallest
    right singular vector comes from inverse power iteration on its LU
    factors from a fixed start (deterministic).
    Returns dict(amat, rates, segs, hs, y): y (nodes, 2G+C) with an
    arbitrary common scale and phase; y is None when _ms_layout gives up or
    when the system is exactly singular in floating point (no LU) and has
    more than _MS_DENSE_MAX unknowns for the dense SVD fallback. info: if a
    dict is given, 'residual' is set to ||big*y|| relative to the largest
    block norm (~0 when critical). bc: the faces (_ms_steady_system)."""
    n = 2*G+len(precursors)
    system = _ms_steady_system(regions, precursors, betas, chis, G, loop_time_s,
                               return_fraction, scale, rates, refine, **_bckw(bc))
    out = dict(amat=system['amat'], rates=system['rates'], segs=None, hs=None,
               y=None)
    if system['big'] is None:
        return out
    segs, hs, trans, big = system['segs'], system['hs'], system['trans'], system['big']
    nn = len(segs)+1
    try:
        lu = splu(big)
    except RuntimeError:            # exactly singular in floating point
        if big.shape[0] > _MS_DENSE_MAX:
            return out              # too large for the dense fallback
        y = la.svd(big.toarray())[2][-1].conj()
    else:
        y = np.ones(n*nn, dtype=complex)
        for _ in range(4):
            y = lu.solve(lu.solve(y, trans='H'))
            y = y/np.linalg.norm(y)
    if info is not None:
        # smallest singular value estimate ||big*y|| (||y|| = 1) relative to
        # the largest block norm: ~0 at a critical sigma_a
        info['residual'] = float(np.linalg.norm(big@y)/max(
            1., max(np.abs(t).sum(axis=1).max() for t in trans)))
    out.update(segs=segs, hs=hs, y=y.reshape(nn, n))
    return out


def _ms_matrix(rows, cols, vals, blocks, n: int, nn: int) -> sp.csc_matrix:
    """Sparse multiple-shooting matrix: boundary rows 0..n-1 (rows, cols,
    vals) and, for segment j, the transition rows n*(j+1)..n*(j+1)+n-1 with
    +I on node j+1 and -blocks[j] on node j."""
    ns = len(blocks)
    ii, jj = np.repeat(np.arange(n), n), np.tile(np.arange(n), n)
    row0 = n*(np.arange(ns)+1)
    idn = (row0[:, None]+np.arange(n)[None, :]).ravel()
    return sp.csc_matrix(
        (np.concatenate([np.asarray(vals, dtype=complex), np.ones(idn.size),
                         -np.stack([b.ravel() for b in blocks]).ravel()]),
         (np.concatenate([rows, idn, (row0[:, None]+ii[None, :]).ravel()]),
          np.concatenate([cols, idn,
                          ((n*np.arange(ns))[:, None]+jj[None, :]).ravel()]))),
        shape=(n*nn, n*nn))


def _ms_node(segs, x: float, region: int | None = None,
             starts: np.ndarray | None = None) -> int:
    """Index of the segment whose node is at or left of x (kept inside
    `region` when given); starts: the node positions, if precomputed."""
    if starts is None:
        starts = np.array([s[1] for s in segs])
    ns = len(segs)
    j = int(np.clip(np.searchsorted(starts, x, side='right')-1, 0, ns-1))
    if region is not None:          # stay in the cell's own region
        while j > 0 and segs[j][0] > region:
            j -= 1
        while j < ns-1 and segs[j][0] < region:
            j += 1
    return j


def _ms_points(segs, mats, nodes, xs) -> np.ndarray:
    """States at the points xs, each propagated from the node at or left of
    it (at most one segment)."""
    out = []
    starts = np.array([s[1] for s in segs])
    for x in np.asarray(xs, dtype=float):
        j = _ms_node(segs, x, starts=starts)
        r, xn = segs[j]
        out.append(la.expm(mats[r]*(x-xn))@nodes[j])
    return np.array(out)


def _ms_cells(regions, segs, mats, rates, nodes, cells, comps) -> np.ndarray:
    """Exact cell averages of the state components comps over cells
    ((x_left, width) pairs, each inside one region), shape (len(cells),
    len(comps)), by the augmented-matrix integral of _cell_averages from the
    multiple-shooting states. A cell is integrated from its left-edge state
    (propagated from the node at or left of it) unless that spans more than
    2*_MS_GROWTH e-folds of the region's fastest mode; it is then split at
    the nodes inside it, each piece integrated from its own node-propagated
    start, so no integral amplifies roundoff by more than ~exp(2*_MS_GROWTH)."""
    dim = nodes.shape[1]
    out = np.empty((len(cells), len(comps)), dtype=complex)
    starts = np.array([s[1] for s in segs])
    for q, (xa, dx) in enumerate(cells):
        xm = xa+0.5*dx
        region = next(k for k, (x0, x1, _) in enumerate(regions) if x0 <= xm <= x1)
        j = _ms_node(segs, xa, region, starts)
        r, xn = segs[j]
        if rates[r]*(xa+dx-xn) <= 2.*_MS_GROWTH:
            pieces = [(xa, dx)]
        else:
            cuts = []               # the region's nodes inside the cell
            k = j+1
            while k < len(segs) and segs[k][1] < xa+dx:
                if segs[k][0] == r and segs[k][1] > xa:
                    cuts.append(segs[k][1])
                k += 1
            edges = [xa]+cuts+[xa+dx]
            pieces = [(a, b-a) for a, b in zip(edges[:-1], edges[1:])]
        acc = np.zeros(len(comps), dtype=complex)
        for pa, pw in pieces:
            jp = _ms_node(segs, pa, region, starts)
            z = la.expm(mats[r]*(pa-segs[jp][1]))@nodes[jp]
            for k, c in enumerate(comps):
                F = np.zeros((dim+1, dim+1), dtype=complex)
                F[:dim, :dim] = mats[r]
                F[dim, c] = 1.
                acc[k] += (la.expm(F*pw)@np.append(z, 0.))[dim]
        out[q] = acc/dx
    return out


def _ms_null_states(regions, precursors, betas, chis, G: int, loop_time_s,
                    return_fraction: float, scale, xs,
                    info: dict | None = None, cells=None,
                    refine: int = 1,
                    bc: tuple[str, str] = _REFLECTING) -> np.ndarray:
    """Steady null state at the points xs (in [0, L]) by multiple shooting,
    as an independent check of the single-shooting state. Each region is cut
    into equal segments of at most min(_MS_SEG, _MS_GROWTH/rate) cm, rate
    the region's fastest spatial rate max|Re eig(A_r)| (_ms_layout), so no
    segment amplifies roundoff by more than ~exp(_MS_GROWTH), however long
    or stiff the slab (_ms_steady_nodes solves for the node states). The
    state at each x in xs is propagated from the node at or left of it (at
    most one segment). Returns (len(xs), 2G+C) states with an arbitrary
    common scale and phase. cells: if given as (x_left, width) pairs (cells
    inside one region each), the exact cell averages of phi_g over those
    cells are returned instead, shape (len(cells), G) (_ms_cells; xs is
    then ignored). When no node states are computed (_ms_steady_nodes: too
    many segments, or an exactly singular system too large for the dense
    fallback), the result is all NaN (the estimate is then inf: refused).
    What this guarantees is bounded roundoff growth inside the solve, not
    an accurate null vector: the node states are as well determined as the
    null space of the multiple-shooting system itself, which is set by the
    separation of the critical mode from the next one (the physical
    problem's own conditioning) rather than by the exp(rate*L) spread of
    single shooting; the agreement with independent extended-precision
    references is measured (see the _NULL_TOL comment), not proven. info,
    refine, bc: see _ms_steady_nodes and _ms_layout."""
    n = 2*G+len(precursors)
    ms = _ms_steady_nodes(regions, precursors, betas, chis, G, loop_time_s,
                          return_fraction, scale, info=info, refine=refine,
                          **_bckw(bc))
    if ms['y'] is None:
        shape = (len(xs), n) if cells is None else (len(cells), G)
        return np.full(shape, np.nan, dtype=complex)
    if cells is None:
        return _ms_points(ms['segs'], ms['amat'], ms['y'], xs)
    return _ms_cells(regions, ms['segs'], ms['amat'], ms['rates'], ms['y'],
                     cells, [2*g for g in range(G)])


# Root-aware determinacy. The determinacy checks
# (_cell_average_error, _harmonic_error) compare the returned
# single-shooting state or response with a multiple-shooting solve of the
# same problem. At a supplied sigma_a both solves are at that sigma_a: the
# check measures how well the state AT sigma_a is computed, and the
# accuracy of sigma_a itself is the caller's (any sigma_a within
# _CRIT_RTOL of a root passes as critical). On the default path sigma_a is
# the critical_sigma_a scan root, and its offset from the exact root is a
# further error of the returned state that a check at the same sigma_a
# cannot see: the steady state moves with the offset, and the response at
# low frequency, ~1/(i omega Lambda - rho) with rho the reactivity of the
# offset, moves most (shipped 0.3.0 2-G, L = 166 cm, open inlet, a scan
# root 2.5e-6 off: the multiple-shooting response moves by 6.5e-3 at
# 0.1 rad/s, 1.3e-3 at 10 rad/s and 3e-5 at 1e3 rad/s). Near the
# resolvable length the single-shooting det does not resolve the root: its
# computed zero is biased, not only noisy, its sign consistent on both
# sides of a zero up to ~1e-5 from the exact root. So no det-sign bracket
# of the single-shooting system contains the exact root reliably (on the
# test sets, sampled at relative offsets 1e-5*2**-k from the root, the exact
# root lies outside the interval in which that det's sign agrees with its
# sign at sigma_a*(1 -+ _CRIT_RTOL) for 38 of 340 steady configurations, 23
# of them roots the scan returns, up to 40 times beyond it, and for 10 of
# 60 harmonic ones, up to 14 times: shipped 2-G, 159 cm, 8 s loop r = 1,
# root 5.6e-7 off, the sign consistent down to 3.9e-8). The
# multiple-shooting system's det is mathematically the same function of
# sigma_a up to a constant sign: eliminating its transition rows
# y_{j+1} - E_j*y_j leaves det(B0 + B1*E_N...E_1), its boundary rows
# applied to the composite transition, with sign +1 for any segment count;
# those rows are the rows of the single-shooting boundary system
# (_boundary_system) in another order (J_g(0) for every g, then J_g(L) for
# every g, then the precursor rows; _boundary_system interleaves J_g(0) and
# J_g(L)), so det_MS = (-1)**(G*(G - 1)/2)*det_SS (the opposite sign for
# G = 2 and 3). Only sign changes are used. Computed from the LU
# factors of a block system whose blocks grow roundoff by at most
# exp(_MS_GROWTH), its zero is resolved: _ms_root bisects its sign
# (_ms_det_sign) within sigma_a*(1 -+ _CRIT_RTOL) to a relative width
# below _MS_ROOT_RTOL = 1e-13, the scan's own bisection width, and the
# final bracket (7.4e-14 wide) is the root's resolved bracket. Against the
# decimal truth (70 or 250 digits) it
# contains the exact root on 393 of the 396 test problems whose window
# brackets one (2-G and 1-G, the stiff set included) and misses it by at
# most 7.9e-16 (a few ulps) on the other 3, where the scan's roots lie up
# to 6e-6 off; the window brackets no root only about judged roots 1.1e-5
# or more off, all refused by the scan. On the default path the checks
# then solve the multiple-shooting problem at the point of that bracket
# nearest the scan root (_check_factor): the scan root itself, and the
# check exactly the one at the scan root, whenever the bracket contains it
# (the scan root is then confirmed to 1e-13; the shipped 1-G cases), else
# the nearer end, within 1e-13 of the exact root (a state moves by at most
# ~1e4 times the relative offset of its sigma_a on these sets, so any point
# of the bracket gives the same estimate to < 1e-9). They then compare the
# returned state with the fundamental at the exact root: the estimate
# (1.25 x that per-group discrepancy, the definition and the factor
# unchanged) includes the scan root's offset, and the decision follows the
# returned state's error against the physical fundamental. Measured (see
# the _NULL_TOL comment): estimate / true 1.20-1.37 for the steady cell
# averages at the roots the scan returns and 1.250-1.252 for the harmonic
# responses, as at the double nearest the exact root, and the
# criterion holds at the scan root on the native and the Haswell OpenBLAS
# kernels (no state or response with a true error above 1e-3 accepted, no
# accurate one refused outside the 1.25 margin). A root offset never
# shrinks the error of the state, but adding the multiple-shooting state's
# change over [scan root, multiple-shooting root] to the estimate at the
# scan root (a triangle-inequality bound) overstates it (estimate / true up
# to 10.6, harmonic) and cannot undo an estimate at the scan root that
# already exceeds the true error, so accurate responses are refused (4
# outside the 1.25 margin on the harmonic test set, against 0 for the
# estimate at the root). When the window brackets no root of that det, the
# scan root is not confirmed and the references raise ValueError.
# critical_sigma_a's own probe-state test is unchanged: it selects the
# mode (positivity) and refuses undetermined roots, and the state it
# judges is not returned (on the test sets every scan root it accepts has
# probe states accurate to 7.5e-4 against the exact-root truth, and the 4
# it refuses with probe states accurate to 1e-3 or better lie inside the
# 1.25 margin, 8.2e-4 to 9.3e-4). Callers that supply a scan root
# (run_case's harmonic sweep passes the static reference's sigma_a) pass
# root_bracket with it, the bracket that static_reference_cell_averages
# returns: the check then solves at that root as on the default path (the
# bracket's end signs are re-checked, two LU factorizations, and a wider
# bracket is bisected to _MS_ROOT_RTOL). Cost: locating the root takes ~30
# LU factorizations of the multiple-shooting steady system (13-34 ms on the
# test sets and the shipped cases), once per default-path call; the check
# itself costs what it did (one multiple-shooting solve, at another
# sigma_a). The shipped 2-G case workflow takes 5.5 s before and after.
_MS_ROOT_RTOL = 1e-13


def _perm_parity(perm) -> float:
    """Sign (+1. or -1.) of the permutation given as an index array."""
    perm = np.asarray(perm)
    seen = np.zeros(perm.size, dtype=bool)
    cycles = 0
    for i in range(perm.size):
        if not seen[i]:
            cycles += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = int(perm[j])
    return -1. if (perm.size-cycles) % 2 else 1.


def _ms_det_sign(regions, precursors, betas, chis, G: int, loop_time_s,
                 return_fraction: float, scale,
                 bc: tuple[str, str] = _REFLECTING) -> float:
    """Sign of det of the multiple-shooting steady system at scale
    (_ms_steady_system), mathematically the sign of det of the
    single-shooting boundary system up to the constant factor
    (-1)**(G*(G - 1)/2) of the boundary-row order (see the comment above;
    only sign changes are used): -1., +1., 0.
    when SuperLU finds it exactly singular, NaN when _ms_layout gives up or
    a pivot is not finite. From SuperLU's P_r*A*P_c = L*U with unit L:
    det(A) = sign(P_r)*sign(P_c)*prod(diag U); the system is real at
    omega = 0. Deterministic. bc: the faces (_ms_steady_system)."""
    big = _ms_steady_system(regions, precursors, betas, chis, G, loop_time_s,
                            return_fraction, scale, **_bckw(bc))['big']
    if big is None:
        return float('nan')
    try:
        lu = splu(big)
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


def _ms_root(regions, precursors, betas, chis, G: int, loop_time_s,
             return_fraction: float, scale, lo: float = 1.-_CRIT_RTOL,
             hi: float = 1.+_CRIT_RTOL,
             start: float | None = 1.,
             bc: tuple[str, str] = _REFLECTING) -> tuple[float, float] | None:
    """Resolved bracket (lo, hi) of common factors of scale (every group's
    sigma_a multiplied by one factor) within which the multiple-shooting
    det changes sign (_ms_det_sign), bisected to hi - lo < _MS_ROOT_RTOL
    (relative: the factors are ~1), the first midpoint at start when it
    lies inside; (f, f) when the det vanishes at f. A bracket already
    narrower costs only its two end signs. None when det has no sign change
    across [lo, hi]; (nan, nan) when a sign cannot be computed (_ms_layout
    gives up). See the comment above."""
    def sign(f: float) -> float:
        return _ms_det_sign(regions, precursors, betas, chis, G, loop_time_s,
                            return_fraction, scale*f, **_bckw(bc))

    nan = float('nan')
    s_lo, s_hi = sign(lo), sign(hi)
    if not (np.isfinite(s_lo) and np.isfinite(s_hi)):
        return nan, nan
    if s_lo == 0.:
        return lo, lo
    if s_hi == 0.:
        return hi, hi
    if s_lo == s_hi:
        return None
    mid = start if start is not None and lo < start < hi else 0.5*(lo+hi)
    for _ in range(200):
        if hi-lo < _MS_ROOT_RTOL:
            break
        s = sign(mid)
        if not np.isfinite(s):
            return nan, nan
        if s == 0.:
            return mid, mid
        if s == s_lo:
            lo = mid
        else:
            hi = mid
        mid = 0.5*(lo+hi)
    return lo, hi


def _root_bracket_arg(root_bracket) -> tuple[float, float]:
    """Validate a caller's root_bracket: two finite factors with
    1 - _CRIT_RTOL <= lo <= hi <= 1 + _CRIT_RTOL."""
    try:
        lo, hi = (float(x) for x in root_bracket)
    except (TypeError, ValueError):
        raise ValueError('root_bracket must be a pair (lo, hi) of common sigma_a '
                         'factors, as static_reference_cell_averages returns it') from None
    if not (np.isfinite(lo) and np.isfinite(hi)
            and 1.-_CRIT_RTOL <= lo <= hi <= 1.+_CRIT_RTOL):
        raise ValueError(
            f'root_bracket (lo, hi) must satisfy 1 - {_CRIT_RTOL:.0e} <= lo <= hi '
            f'<= 1 + {_CRIT_RTOL:.0e} (factors of the supplied sigma_a)')
    return lo, hi


def _resolved_root(regions, precursors, betas, chis, G: int, loop_time_s,
                   return_fraction: float, scale, supplied: bool, root_bracket,
                   length: float,
                   bc: tuple[str, str] = _REFLECTING) -> tuple[float, float] | None:
    """The criticality root at which the determinacy checks solve the
    multiple-shooting problem (see the comment above): None for a supplied
    sigma_a without root_bracket (the checks solve at sigma_a itself);
    otherwise the multiple-shooting det's resolved bracket (_ms_root),
    searched within sigma_a*(1 -+ _CRIT_RTOL) about the scan root (default
    path) or within the caller's root_bracket. ValueError when that window
    holds no sign change of the det (the root is not confirmed) or when the
    det cannot be computed (the estimate would be inf)."""
    if supplied and root_bracket is None:
        return None
    if root_bracket is None:
        br = _ms_root(regions, precursors, betas, chis, G, loop_time_s,
                      return_fraction, scale, **_bckw(bc))
    else:
        lo, hi = _root_bracket_arg(root_bracket)
        br = _ms_root(regions, precursors, betas, chis, G, loop_time_s,
                      return_fraction, scale, lo, hi, start=None, **_bckw(bc))
    if br is None:
        if root_bracket is not None:
            raise ValueError(
                'root_bracket does not bracket a sign change of the det of the '
                'multiple-shooting steady system at the supplied sigma_a: pass '
                'the root_bracket that static_reference_cell_averages returned '
                'with that sigma_a')
        raise ValueError(
            'the critical_sigma_a scan root is not confirmed by the '
            'multiple-shooting steady system: its det (mathematically the '
            'single-shooting det, computed without the exp(kappa*L) roundoff '
            'growth) has no sign change for sigma_a*(1 +- '
            f'{_CRIT_RTOL:.0e}) about the scan root, so the root is not resolved '
            f'within that window at L = {length:g} cm (the single-shooting det '
            'sign that placed it is roundoff-biased there)')
    if not np.isfinite(br[0]):
        raise ValueError(_undetermined_message(float('inf'), length))
    return br


def _check_factor(bracket: tuple[float, float] | None) -> float:
    """Common sigma_a factor at which the determinacy checks solve the
    multiple-shooting problem: the point of the resolved root bracket
    nearest the scan root (factor 1), so 1 itself, and the check exactly
    today's at sigma_a, whenever the bracket contains the scan root (the
    scan root is then confirmed to within _MS_ROOT_RTOL), else the nearer
    end (within _MS_ROOT_RTOL of the root). 1 without a bracket."""
    if bracket is None:
        return 1.
    return min(max(1., bracket[0]), bracket[1])


def _root_offset(bracket: tuple[float, float] | None) -> float | None:
    """Relative offset of the check's root (_check_factor) from the scan
    root, for the refusal messages; None without a bracket."""
    if bracket is None:
        return None
    return _check_factor(bracket)-1.


def _shape_discrepancy(a: np.ndarray, b: np.ndarray) -> float:
    """Flux-shape difference of two equally shaped (points, G) arrays of
    flux values (single shooting a, multiple shooting b), PER GROUP. Each
    array is divided by its own entry at the position of the largest |a|
    over all groups: one common factor per array, which removes the
    arbitrary scale and phase and keeps the groups' relative levels (so an
    error in one group's level against the others counts). Each group's
    largest difference is then taken relative to that group's own largest
    normalized |b|, and the worst group is returned: a group far below the
    others (a thermal flux at 1 % of the fast one) is held to the same
    relative accuracy. inf if the pivot entry vanishes, a value is not
    finite, or a group's b vanishes while its difference does not (a group
    that vanishes in both is skipped)."""
    a, b = np.asarray(a), np.asarray(b)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float('inf')
    i = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
    if a[i] == 0 or b[i] == 0:
        return float('inf')
    an, bn = a/a[i], b/b[i]
    worst = 0.
    for g in range(a.shape[1]):
        num = float(np.abs(an[:, g]-bn[:, g]).max())
        den = float(np.abs(bn[:, g]).max())
        if den == 0.:
            if num != 0.:
                return float('inf')
            continue
        worst = max(worst, num/den)
    return worst


def _estimate_text(err: float) -> str:
    """The estimate as printed in a refusal; a non-finite one is named."""
    if np.isfinite(err):
        return f'{err:.1e}'
    return (f'{err} (not computable: non-finite or vanishing values, a '
            'singular multiple-shooting system, or a medium too stiff for the '
            f'check, over {_MS_MAX_SEGS} segments of at most {_MS_GROWTH:g} '
            'e-folds)')


def _root_text(offset: float | None) -> str:
    """The root-aware part of a refusal: where the check solved."""
    if not offset:          # None, or the scan root confirmed by the bracket
        return ''
    return ('; the multiple-shooting solve is at that system\'s own '
            'criticality root, which lies '
            f'{abs(offset):.1e} (relative) from the critical_sigma_a scan root '
            'the state is computed at, so the estimate includes the error from '
            'that offset (the single-shooting det sign resolves the root only '
            'that finely here)')


def _undetermined_message(err: float, length: float,
                          offset: float | None = None) -> str:
    return ('the steady null state is numerically undetermined: its '
            f'estimated flux-shape error {_estimate_text(err)} '
            '(each group relative to its own flux maximum, worst group; '
            f'{_NULL_EST_FACTOR:g} x its difference from an '
            'independent multiple-shooting solve of the same steady system) '
            f'exceeds {_NULL_TOL:.0e} (single-shooting roundoff amplified '
            f'across L = {length:g} cm): the computed flux shape is not '
            'confirmed to that tolerance for this material at this slab length '
            'and mesh'+_root_text(offset))


def _null_state_error(regions, precursors, betas, chis, G: int, loop_time_s,
                      return_fraction: float, scale, xs, states,
                      bc: tuple[str, str] = _REFLECTING) -> float:
    """Estimated flux-shape error of single-shooting states (rows: points
    xs, columns: the 2G+C state): _NULL_EST_FACTOR times their discrepancy
    from the multiple-shooting solve at the same points, per group, worst
    group (_shape_discrepancy; see the _NULL_TOL comment)."""
    flux = [2*g for g in range(G)]
    ms = _ms_null_states(regions, precursors, betas, chis, G, loop_time_s,
                         return_fraction, scale, xs, **_bckw(bc))
    return _NULL_EST_FACTOR*_shape_discrepancy(np.asarray(states)[:, flux],
                                               ms[:, flux])


def _sampled_cells(mesh: Mesh1D) -> np.ndarray:
    """Indices of the cells the determinacy checks compare: about _MS_SEG cm
    apart, always including the first and the last cell."""
    nc = mesh.n_cells
    k = max(1, int(np.ceil(mesh.length/_MS_SEG)))
    return np.unique(np.rint(np.linspace(0., nc-1., k+1)).astype(int))


def _cell_average_error(regions, precursors, betas, chis, G: int, loop_time_s,
                        return_fraction: float, scale, mesh: Mesh1D,
                        phi_av, bc: tuple[str, str] = _REFLECTING) -> float:
    """Estimated flux-shape error of the returned cell averages phi_av (per
    group): _NULL_EST_FACTOR times their discrepancy from the
    multiple-shooting cell averages at cells about _MS_SEG cm apart, always
    including the first and the last cell, each group relative to its own
    maximum, worst group (_shape_discrepancy). The multiple-shooting solve is
    at scale: the returned state's own sigma_a, or on the root-aware path
    the multiple-shooting root (_check_factor; see the comment above
    _MS_ROOT_RTOL)."""
    idx = _sampled_cells(mesh)
    left = mesh.cell_centers-mesh.cell_widths/2
    ms = _ms_null_states(regions, precursors, betas, chis, G, loop_time_s,
                         return_fraction, scale, None,
                         cells=[(left[i], mesh.cell_widths[i]) for i in idx],
                         **_bckw(bc))
    ss = np.array([np.asarray(phi_av[g])[idx] for g in range(G)]).T
    return _NULL_EST_FACTOR*_shape_discrepancy(ss, ms)


def _require_determined(regions, precursors, betas, chis, G: int, loop_time_s,
                        return_fraction: float, scale, mesh: Mesh1D,
                        phi_av, length: float,
                        offset: float | None = None,
                        bc: tuple[str, str] = _REFLECTING) -> None:
    """Raise ValueError when the returned steady cell averages differ from
    the multiple-shooting solve at scale by more than _NULL_TOL
    (_cell_average_error). scale is the check's: the multiple-shooting root
    on the root-aware path (_resolved_root; offset, its relative distance
    from the scan root, is then named in the message)."""
    err = _cell_average_error(regions, precursors, betas, chis, G, loop_time_s,
                              return_fraction, scale, mesh, phi_av, **_bckw(bc))
    if not err <= _NULL_TOL:
        raise ValueError(_undetermined_message(err, length, offset))


def _harmonic_error(regions, precursors, betas, chis, G: int, loop_time_s,
                    return_fraction: float, scale, omega: float,
                    delta_sigma_a: float, mesh: Mesh1D, av,
                    bc: tuple[str, str] = _REFLECTING) -> float:
    """Estimated error of the harmonic response av (per group, every cell)
    that harmonic_reference_cell_averages computed by single shooting:
    _NULL_EST_FACTOR times its largest difference from an independent
    multiple-shooting solve of the same problem at the _sampled_cells, each
    group relative to that group's largest |response| there, maximized over
    the groups (the case check compares every group's transfer function, and
    the thermal response is ~2x below the fast one on the shipped 0.3.0
    material, 0.46 at 1e3 rad/s, so a common denominator would hide its
    error). This
    is the error of the returned response as a whole: the steady null state
    that builds the forcing, its normalization and the dynamic solve. The
    multiple-shooting solve: the steady null state at the nodes
    (_ms_steady_nodes) is normalized to a unit fission production integral
    (integrated segment by segment) and forces the dynamic node states y
    through y_{j+1} = E11_r*y_j + E12_r*s_j, with E_r = expm([[A_omega,
    B], [0, A_0]]*h_r) and B = delta_sigma_a on the J_0 row (the forcing
    -delta_sigma_a*phi0_0), under the dynamic boundary rows of
    _boundary_system (H_i(omega)); a sparse LU solve, deterministic. Its
    segments span at most _MS_GROWTH e-folds of the faster of A_omega and
    A_0 (_ms_layout). inf when the check cannot be made (_ms_layout gives
    up, a singular system, a non-finite or vanishing production integral,
    non-finite values, a group whose multiple-shooting response vanishes
    while the returned one does not). The multiple-shooting problem is
    solved at scale: the returned response's own sigma_a, or on the
    root-aware path the multiple-shooting root (_check_factor; see the
    comment above _MS_ROOT_RTOL), so the estimate then includes the scan
    root's offset, which moves the low-frequency response most."""
    n = 2*G+len(precursors)
    a_w = [_a_matrix(_scaled(p, scale), precursors, omega, betas, chis)
           for _, _, p in regions]
    a_0 = [_a_matrix(_scaled(p, scale), precursors, 0., betas, chis)
           for _, _, p in regions]
    rates = [max(_growth_rate(aw), _growth_rate(a0)) for aw, a0 in zip(a_w, a_0)]
    ms = _ms_steady_nodes(regions, precursors, betas, chis, G, loop_time_s,
                          return_fraction, scale, rates=rates, **_bckw(bc))
    if ms['y'] is None:
        return float('inf')
    segs, hs, s = ms['segs'], ms['hs'], ms['y']
    # unit fission production: sum_g int nu_sigma_f,g phi_g dx = 1
    prod = 0.+0.j
    for r, (_, _, p) in enumerate(regions):
        W = np.zeros((n+1, n+1), dtype=complex)
        W[:n, :n] = a_0[r]
        for g in range(G):
            W[n, 2*g] = p['nu_sigma_f'][g]
        Ew = la.expm(W*hs[r])
        for j, (rr, _) in enumerate(segs):
            if rr == r:
                prod += (Ew@np.append(s[j], 0.))[n]
    if not (np.isfinite(prod) and prod != 0):
        return float('inf')
    s = s/prod
    mats, e11, e12 = [], [], []
    for r in range(len(regions)):
        P = np.zeros((2*n, 2*n), dtype=complex)
        P[:n, :n] = a_w[r]
        P[n:, n:] = a_0[r]
        P[1, n] = delta_sigma_a
        E = la.expm(P*hs[r])
        mats.append(P)
        e11.append(E[:n, :n])
        e12.append(E[:n, n:])
    ns = len(segs)
    nn = ns+1
    rows: list = []
    cols: list = []
    vals: list = []
    for g in range(G):
        k0, kL = _face_component(bc, g)
        rows += [g, G+g]
        cols += [k0, (nn-1)*n+kL]
        vals += [1., 1.]
    for i, p in enumerate(precursors):
        hl = 0. if loop_time_s is None else loop_transfer(
            omega, p['lambda'], loop_time_s, return_fraction)
        rows += [2*G+i, 2*G+i]
        cols += [2*G+i, (nn-1)*n+2*G+i]
        vals += [1., -hl]
    big = _ms_matrix(rows, cols, vals, [e11[r] for r, _ in segs], n, nn)
    rhs = np.zeros(n*nn, dtype=complex)
    for j, (r, _) in enumerate(segs):
        rhs[n*(j+1):n*(j+2)] = e12[r]@s[j]
    try:
        y = splu(big).solve(rhs).reshape(nn, n)
    except RuntimeError:            # exactly singular in floating point
        return float('inf')
    idx = _sampled_cells(mesh)
    left = mesh.cell_centers-mesh.cell_widths/2
    ms_av = _ms_cells(regions, segs, mats, rates, np.hstack([y, s]),
                      [(left[i], mesh.cell_widths[i]) for i in idx],
                      [2*g for g in range(G)])
    ss = np.array([np.asarray(av[g])[idx] for g in range(G)]).T
    if not (np.all(np.isfinite(ss)) and np.all(np.isfinite(ms_av))):
        return float('inf')
    worst = 0.
    for g in range(G):
        num = float(np.abs(ss[:, g]-ms_av[:, g]).max())
        den = float(np.abs(ms_av[:, g]).max())
        if den == 0.:
            if num != 0.:
                return float('inf')
            continue
        worst = max(worst, num/den)
    return _NULL_EST_FACTOR*worst


def _not_positive_message(supplied: bool) -> str:
    """Refusal of a determined steady null state that is not a positive
    fundamental mode. A supplied sigma_a may be critical for another mode.
    The scan's own root (supplied False) is never one with a flux value
    below minus its estimated error: the scan returns a root whose probe
    flux is positive (1-group: above that error), or (1-group) the largest
    root it found, with no undetermined root or higher mode above it, whose
    smallest flux lies within that error of zero and whose
    multiple-shooting re-solve resolves no negative lobe either
    (_ms_negative_lobe), such as a flux tail below the state's accuracy
    whose sign, and the orientation rule it can flip, roundoff decides.
    The message does not send the user back to the scan root."""
    if supplied:
        return ('the steady null state at the supplied sigma_a is not a '
                'positive fundamental mode (a higher spatial or energy mode may '
                'be critical there): omit sigma_a to let critical_sigma_a scan '
                'for the fundamental, the largest root, which it returns only '
                'with a determined state with no resolved negative flux lobe, '
                'raising otherwise')
    return ('the steady null state at the critical_sigma_a scan root is not '
            'positive on the probe grid: the scan returned it as the largest '
            'root it found (no root with a numerically undetermined state or '
            'a negative flux lobe above it), with a determined state whose '
            'flux is negative only within the state\'s estimated error (e.g. a '
            'flux tail below the state\'s accuracy) and whose multiple-shooting '
            're-solve resolves no negative lobe either, so its positivity is '
            'decided by roundoff and not confirmed')


def _harmonic_undetermined_message(err: float, omega: float,
                                   length: float,
                                   offset: float | None = None) -> str:
    return (f'the harmonic response at omega = {omega:g} rad/s is numerically '
            f'undetermined: its estimated error {_estimate_text(err)} '
            '(relative to each '
            'group\'s response maximum, worst group; '
            f'{_NULL_EST_FACTOR:g} x its '
            'difference from an independent multiple-shooting solve of the '
            f'same steady and dynamic system) exceeds {_NULL_TOL:.0e} '
            '(single-shooting roundoff amplified across '
            f'L = {length:g} cm, which grows with omega): the computed response '
            'is not confirmed to that tolerance at this frequency, slab length '
            'and mesh'+_root_text(offset))


# 1-group criticality scan (critical_sigma_a). Every region's sigma_a is
# multiplied by one common scale f; det(M(f)) of the steady boundary system
# has one root per steady mode. The fundamental is the LARGEST root and the
# only one whose flux is positive: the steady operator (diffusion, prompt
# fission and the delayed source, a positive operator of the flux for a
# return H_i in [0, 1]) has a principal eigenvalue with a positive
# eigenfunction that falls strictly with f (sigma_a >= 0 and > 0 somewhere),
# and every other eigenvalue lies below it (Krein-Rutman). So no root lies
# above the fundamental and no other root has a positive flux. A computed
# state is judged against its own estimated error err (_null_state_error at
# the 401 probe points, relative to the largest |flux|): a determined root
# whose flux exceeds err*max at every probe point is certified positive,
# the fundamental, whatever was or was not found above it, and one with a
# flux value below -err*max is a higher mode with the fundamental above it.
# A smallest flux within err*max of zero carries no sign: such a state can
# be the fundamental with a tail below its accuracy or a higher mode whose
# negative lobe is. The local fundamental of a decoupled, less reactive part
# is such a mode: in fuel A | thick absorber | fuel B with A the more
# reactive, the B-localized mode is negative in A only far below the
# state's accuracy (an example: computed min/max 4.6e-13 > 0 against an
# estimate of 6.6e-12; without the margin the scan certified it and both
# references accepted it as the fundamental). Integrating the
# fundamental's balance over the slab (reflecting faces, continuous
# current, u*C_i' = beta_i*nu_sigma_f*phi - lambda_i*C_i) bounds f:
# f*int sigma_a phi = int nu_sigma_f phi - u*sum_i (1 - H_i)*C_i(L) with
# 0 <= u*sum_i (1 - H_i)*C_i(L) <= beta_T*int nu_sigma_f phi (beta_T the
# total delayed fraction), so (1 - beta_T)*min <= f <= max of
# nu_sigma_f,r/sigma_a,r over the regions with sigma_a,r > 0; a uniform
# medium has f in [1 - beta_T, 1]*nu_sigma_f/sigma_a. A fissile region
# without absorption (nu_sigma_f > 0, sigma_a = 0) leaves no upper bound.
#
# critical_sigma_a first runs the original grid over the root medium's
# sigma_a in [0.4, 1]*nu_sigma_f (_grid_bracket_1g) and returns its root
# unchanged, bit for bit, when that root's state is determined and
# certified positive (sign_class). The grid resolves a
# sign change only per 0.3 % cell: a cell holding the fundamental and mode 1
# (an even count) shows none, and the grid returned a higher mode silently
# (for example with the shipped beta = 0.0064 with D = 0.3 cm on an open inlet at
# L >= 500 cm, beta = 4e-5 at L = 600 and 1000 cm; 26 of the 672 uniform
# configurations of a test sweep); a region set more
# reactive than its root medium has its fundamental above the grid;
# a non-fissile root medium has no grid. In those cases
# (no grid root, or one that is undetermined or not certified positive)
# _scan_1g walks the bounds downward in cells of _SCAN_CELL = 0.3 % of the
# upper bound, bisects each sign change (or exact zero of det) and returns
# the first root whose state is determined and certified positive. A
# determined root that is not restricts the search to the scales above it;
# each further pass walks cells _SCAN_REFINE = 8 times smaller, the last
# one below _CRIT_RTOL (two roots closer than that cannot be told apart:
# the references refuse a root with a second one inside its +-_CRIT_RTOL
# window), at most _SCAN_MAX_CELLS cells a pass. Such a root is a higher
# mode when a flux value lies below -err*max (a negative lobe: 'negative');
# otherwise its sign is not resolved on the single-shooting state: a flux
# tail far below the maximum, e.g. in a weakly fissile half 500 cm long or
# beyond a thick absorber, is computed to the state's absolute accuracy
# only, so its sign, and the orientation rule of _fundamental_sign that a
# negative tail value flips, are roundoff. When no certified root is found,
# the largest unresolved root is returned provided it is the largest root
# found: no higher mode lies above it (the fundamental would lie higher
# still) and no undetermined root does (it can be the fundamental:
# for example, a fuel | absorber | fuel slab whose fundamental and modes
# 1 and 2 were undetermined returned mode 3 as unresolved). "Found" is the
# limit of that rule: the walk sees a root only as a det sign change between
# neighbouring scales, so two roots closer than its final cell are found only
# when a cell edge of the final pass falls between them (otherwise they show
# no sign change at any refinement and are not found; on three
# test sets 37 of 101, 31 of 117 and 4 of 19 such pairs were
# found). Two equally reactive parts of the slab
# decoupled by absorbers give such a pair (by mirror symmetry, or by
# accident: a split below about 6e-6), and the next root down can be the
# local fundamental of a less reactive part, whose negative lobes in the
# pair's parts lie far below the single-shooting state's accuracy
# (for example fuel | absorber | fuel | absorber | fuel without
# precursors, kappa*d = 15 per absorber, the outer fuels' pair 1.1763124515
# split by 1.6e-18 (exact); the middle fuel's mode 2, 1.124339, was returned as
# unresolved and both references accepted it: its computed probe flux
# minimum is +2.5e-8 of the maximum, the exact one -1.5e-8). An unresolved
# state is therefore judged again on the multiple-shooting state
# (_ms_negative_lobe), whose roundoff does not grow like exp(rate*L):
# 'negative' when that resolves a negative lobe, else 'unresolved'. Without
# precursors that state is accurate relative to the local flux (against a
# 90-digit decimal transfer-matrix solution: 3e-21 at a -1.5e-8 lobe, 4e-27
# at a -8.5e-15 one), but at a root offset e from the multiple-shooting
# system's own singular point it carries a term e*S(x), S of the order of
# the maximum where the flux is tiny with precursors: in the upstream
# reflector of a fundamental with an open inlet, -8.5e-15 of the maximum at
# e ~ 8e-15, linear in e and of the other sign past the singular point. So
# the sign is judged at both ends of a bracket of that point and against the
# local roundoff of two segment layouts. A single solve with one global
# error estimate misses lobes smaller than
# ~2e-13 of the maximum, as a mode localized at a face beyond a thick
# absorber carries (A | absorber | A'' tuned to A | absorber of kappa*d 30
# or more | X at the face: mode 2 returned), and keeps such a fundamental
# from a false 'negative' only by its 1e3*eps floor, 7.7 times above the
# largest e*S term on the sets below. A lower mode whose lobes the re-solve
# cannot resolve either (within the e*S term, ~1e-12 of the maximum with
# precursors, or below the local roundoff) and that lies below an unfound
# pair would be returned, silently, as the largest root found;
# critical_sigma_a therefore checks every unresolved
# return against an independent finite-volume Perron root of the same
# steady problem and raises ValueError unless the two agree to _DOM_TOL of
# the upper bound (see the comment above _DOM_TOL): all 78 returns below
# raise (an example: one family,
# beta = 4e-5, lambda = 0.08 /s, u = 100 cm/s, open inlet, root medium B;
# fuel A | absorber (kappa*d 14.9) | fuel B | absorber (kappa*d 27.8) | a
# less reactive fuel part C at the outlet face, L = 690.6 cm. The fundamental
# 1.1562862524 and mode 1 1.1562843077 are 1.68e-6 apart, below the walk's
# final cell; the scan returned mode 2, 1.11123113691,
# whose lobes in A and B reach -2.85e-14 of the maximum. The
# multiple-shooting residual at the root places the singular point only to
# ~6e-14 relative, and the pair's nodes move ~14 times the relative offset,
# so they are uncertain at ~1e-12: no node-sign rule on that
# double-precision system resolves the lobes. 78 such roots on its sets,
# all with C downstream, an open inlet and beta 2e-5 to 1e-3; mirrored,
# with C at the inlet face, they raise.) The single shooting runs from the
# pair toward C, its stable direction, so the computed lobe signs of those
# 78 states are negative, and both default references refused every one as
# not positive; they now raise the scan's error.
# The references judge an unresolved state by its computed sign
# (_fundamental_sign): they refuse it as not positive when its tail is
# negative and accept it otherwise. Undetermined roots are refused, as in
# the multi-group scan, and a pass that meets one above its first determined
# root ends the walk (finer cells cannot judge them, and stiff slabs carry
# hundreds of roundoff roots). Otherwise the scan raises ValueError saying
# what it found (undetermined roots, higher modes with an unseparated
# fundamental above them, unresolved roots below either, no root).
# Measured (one thread; 1 and 8 threads give identical roots). The
# 726-configuration sweep (D 0.3-2.5 cm,
# L 50-1000 cm, four precursor sets, seven inlets, 54 two-region rows):
# 44 roots change, every one a higher mode before (26 uniform rows, 18
# regions whose more fissile half puts the fundamental 15-20 % above the
# root medium's nu_sigma_f), the rest bit for bit; the default static
# reference accepts all 672 uniform rows (646 before) and 51 of the 54
# region rows (33 before; the 3 refused are the unresolved-tail roots,
# returned as before). 720 region rows (two or three zones, nu_sigma_f
# factors 1 -+ 4e-6 to 1e-3, L 4-25 m): 216 refused before are accepted,
# no other change; 270 near-lossless loops and 353 three-root top cells
# unchanged. The finite-volume fundamental (a different discretization,
# 200 and 400 cells extrapolated) agrees with 8 changed roots within 7e-6,
# its own first-order precursor error (the old roots were 2e-3 to 0.2
# off). 150 random 1-3 region slabs
# (reflectors, strong absorbers, non-fissile root media, 0-1 family,
# L 50-1500 cm) against the FV fundamental at 300 cells: all 115 returned
# roots are the fundamental (median offset 2.6e-6, the FV error); before,
# 89 were and 23 were higher modes. The default static reference accepts
# 112 of them (67 before, all 67 unchanged bit for bit). The scan raises
# for 35, 22 of them roots it used to return although the references
# refused their states as undetermined (stiff absorbers: the computed
# state is roundoff). Uniform slabs with delayed neutrons and no loss
# beyond 30-50 m raise the same way (they used to return a root, wrong in
# 33 of 50 such rows). Two further test sets against
# an independent second-order FV fundamental (generalized eigenproblem,
# Richardson-extrapolated): 300 harsh random slabs (1-4 regions of fuel,
# weak fuel, reflector or strong absorber up to sigma_a = 1 /cm, 0-3
# families, open, closed and random loops, L 20-1500 cm, any absorbing
# root medium) and 160 fuel | absorber | fuel slabs (kappa*d 6-100 in the
# absorber, either fuel the more reactive): all 264 and 102 returned roots
# are the fundamental; without the margin and the undetermined-above rule
# 1 and 29 were higher modes (28 unresolved roots below
# undetermined ones, 2 grid roots positive only within their error, as
# above), which now raise. No fundamental is lost: the default static
# reference accepts 252 and 72 of the returned states (the harmonic one
# at omega = 1 rad/s 251 and 72); without those two rules both also accepted
# 2 of the higher modes. Two returned roots moved by 2.6e-9 and 3.9e-9
# relative (a band of roundoff det sign changes about the root, now the
# largest of it), both refused as undetermined by the references before
# and after. The other sets above return the same roots bit for bit (one
# stiff refusal there, with dets of +-inf and exact zeros, names other
# roundoff roots: see _brackets). Cost (one thread): the test adds
# 20-27 ms to a grid-root scan (30 to 34 ms at the shipped 1-group case
# geometry, 10-14 ms without it, 22-32 ms without the margin's
# 401-point estimate), a walk takes 60-110 ms; slabs with hundreds of
# roundoff roots, and unresolved roots (the walk refines above them down
# to _CRIT_RTOL), take up to 2.4 s for a refusal and 1.9 s for a returned
# root on the harsh set (1.2 s on the decoupled set).
_SCAN_CELL = 3e-3
_SCAN_REFINE = 8
_SCAN_MAX_CELLS = 20000
_SIGN_BRACKETS = (1e-12, 1e-10, 1e-8, 1e-6)

# Independent dominance check of the 1-group unresolved return
# (_fv_perron_scale_1g, run by critical_sigma_a).
# The walk returns a root whose flux sign is unresolved only as the
# largest root FOUND, and it finds a root only as a det sign change, so a
# top pair closer than its final cell (5.9e-6 of the upper bound when every
# pass is walked; coarser when the cell cap or an undetermined root ends the
# walk earlier, and the refusal names the cell walked) is invisible unless a
# cell edge of the final pass
# falls between its roots, and a lower mode below an
# unfound pair whose lobes neither the single-shooting margin nor the
# multiple-shooting re-solve resolves was returned silently (above).
# That return is therefore checked against a second computation of the
# fundamental's common scale f*, by a different discretization and a
# different criterion: the Perron root of a vertex-centred finite-volume
# discretization of the same steady problem, the scale as eigen-parameter
# (_fv_pencil). Unknowns phi and every C_i at the nodes; every region
# boundary is a node, region r gets m_r = max(4, ceil(_DOM_NODES*l_r/L),
# ceil(_DOM_PER_LD*l_r*sqrt(top*sigma_a,r/D_r))) equal intervals (the last
# term only where sigma_a,r > 0; top the walk's upper bound, max of
# nu_sigma_f/sigma_a times 1 + _CRIT_RTOL); lumped node volumes; flux row
# k: the 3-point -(D phi')' (reflecting faces natural, a zero_flux face
# removes its node), + f (sigma_a V)_k phi_k, - (1 - beta_T)(nu_sigma_f
# V)_k phi_k, - sum_i chi_i lambda_i V_k C_i,k; the precursors integrated
# exactly along the flow for a flux linear on each interval (an
# exponential integrator: C_i,k+1 = e^{-a} C_i,k + (beta_i nu_sigma_f h/u)
# (w0 phi_k + w1 phi_k+1), a = lambda_i h/u, w0, w1 > 0; _fv_weights); the
# inlet C_i,0 = H_i C_i,N (H_i = r exp(-lambda_i tau), 0 for an open inlet).
# M(f) = K + f S is a Z-matrix (every off-diagonal entry <= 0, each
# precursor equation the row of the unknown it determines) and S >= 0 is
# diagonal (sigma_a V on the flux rows). For such a family Perron-Frobenius
# gives the discrete form of the Krein-Rutman argument above: M(f) is a
# nonsingular M-matrix exactly when f > f_h, f_h is the largest real root
# of det M(f), and its null vector is positive (on the Frobenius component
# holding the flux, irreducible: diffusion connects every flux node, fission
# and decay the precursor nodes downstream of fuel; components without the
# flux, such as a zero-beta family or precursor nodes upstream of all fuel
# at an open inlet, are nonsingular M-matrices for every f: decay, unit
# diagonal, H_i times the product of e^{-a} < 1). The predicate "every
# pivot of the LU factorization without pivoting is > 0" (leading
# principal minors; _fv_m_matrix) is monotone in f and switches exactly
# once, at f_h, however many other roots lie near it; f_h is bisected on it
# over [0, top*(1 + _DOM_TOL)] to _DOM_BISECT_RTOL*top (_fv_perron_root).
# Level 0 is the mesh above, level k halves every interval k times; levels
# 0 and 1, and further levels up to _DOM_HALVINGS while the mesh difference
# e_k = |f_k - f_{k-1}|/top exceeds _DOM_RES, give the second-order
# Richardson value f_R = (4 f_k - f_{k-1})/3 with e = e_k
# (_fv_perron_scale_1g). A level above _DOM_MAX_UNKNOWNS unknowns, no
# level with e_k <= _DOM_RES, or no root in the bracket: unresolved. So is
# a pencil that is not a Z-matrix (a positive off-diagonal entry, from a
# negative precursor beta, or a negative decay constant at an open inlet),
# where the M-matrix criterion does not apply. critical_sigma_a refuses
# such data at entry (operators.check_precursors), so
# from there this guard is unreachable; it stays as defence in depth.
# Independence: the check shares no numerical kernel with the walk
# (_composite, _steady_system, _state_at, the _ms_* solves, sign_class),
# only input parsing (_group_arrays, _region_tables, _precursor_arrays,
# loop_transfer). The walk sees a root only as a det sign change between
# neighbouring scales (blind to an even cluster inside one cell) and
# certifies it by a flux sign against an estimated error (blind below
# roundoff); the predicate judges no flux sign, only the pivots of an
# M-matrix (no growth, no cancellation away from f_h), and a pair 1.7e-6
# apart does not hide the Perron root. The discrete Perron root converges
# to the continuous principal eigenvalue at second order; e is an
# a-posteriori measure of f_R's error (measured below, not proven).
# Decision (critical_sigma_a, _dominance_refusal): only when the root
# _scan_1g returns was classed 'unresolved' (from the walk, or the refused
# grid root it returns again; a root without a recorded class likewise),
# never on a certified root, the multi-group scan or the references'
# supplied sigma_a. With f_r the returned scale and offsets relative to
# top (the scale of the walk's cells and bisection width; with zero_flux
# faces f* can be near 0): accept iff the check is resolved and |f_r -
# f_R| <= _DOM_TOL*top, returning the walk's double unchanged; else
# ValueError, "a root lies above: the fundamental is not separated" (f_R -
# f_r > _DOM_TOL*top), "the largest root found lies above the discrete
# fundamental: not confirmed" (f_r - f_R > _DOM_TOL*top) or "the
# independent check could not be resolved: not confirmed". It never picks
# a root: it never returns f_R, nor a root other than the walk's, nor
# where the walk raised. The constants are values set beforehand
# (no tuning after results): _DOM_TOL = 1e-4 lies above the scan root's
# own double-precision error on stiff slabs (two
# test rows: 5.1e-6 and 7.9e-6 relative off their decimal roots)
# and far below the wrong returns (1.3e-2 of top and more); _DOM_RES =
# _DOM_TOL/4.
# Measured (one OpenBLAS thread, SkylakeX kernel unless stated). 19 test
# sets (6018 rows; 1924 returned, 844 of them unresolved): the 78
# wrong returns (1, 61 and 16 on the three sets above) raise "a root lies
# above", f_R 1.27e-2 to 5.85e-2 of top above the returned root and within
# 9.3e-7 of top of an independent FV fundamental (within 1.2e-8 of the
# decimal fundamentals of four of them, 1.1562862524 for one),
# and both default references raise the scan's error; the 766 unresolved
# fundamentals are accepted and returned bit for bit (|f_r - f_R| <= 7.7e-6
# of top, median 1.5e-9; on the five largest offsets, 3.4e-6 to 7.7e-6, f_R
# agrees with that FV fundamental to 7.6e-8 of top and, on
# the two test rows above, with the decimal roots to 2.6e-9: the offset is
# the scan root's own error; e <= 2.49e-5; 741, 24 and 1 at 1, 2 and 3
# halvings); every other row (certified returns and refusals) is
# unchanged. A random zero_flux set (300 slabs of 1-3 regions, one or two
# zero_flux faces, 0-2 families, open, looped and closed inlets; 228
# returned): its 35 unresolved returns are accepted (<= 2.4e-8 of top, e <=
# 1.7e-5, at most 3 halvings), no outcome changes. Closed forms:
# nu_sigma_f/sigma_a to 2e-13 of top on a uniform reflecting slab without
# delayed loss; (nu_sigma_f - D (pi/L)^2)/sigma_a to 2e-13 on a bare
# zero_flux slab, 1.2e-12 with one reflecting face; the
# three-fuel slab of the example above _SCAN_CELL gives 1.1562862479 (decimal 1.1562862524: 3.8e-9 of
# top). 1 and 6 threads and the Haswell kernel give the same decisions and
# doubles (f_R itself differs by up to 1.3e-12 of top across kernels). The
# shipped workflows never reach the check (their 1-group roots are certified
# grid roots). Cost per call on the 844 unresolved returns (best of 2, a
# load average of 57-60, indicative): median 0.13 s, p99 0.60 s, max 1.4 s
# (10508 unknowns), after a walk that takes seconds on such slabs; a
# certified root costs nothing more.
# Residual limits: a lower mode within _DOM_TOL*top below the fundamental
# would still be accepted; an unresolved fundamental whose scan root lies
# more than _DOM_TOL*top off it would be refused (none seen; the largest
# offset is 7.7e-6); the multi-group scan and the references' supplied
# sigma_a keep their computed-sign tests; the counts hold for the sets
# sampled, not in general.
_DOM_TOL = 1e-4
_DOM_RES = 2.5e-5
_DOM_NODES = 400
_DOM_PER_LD = 8.0
_DOM_HALVINGS = 3
_DOM_MAX_UNKNOWNS = 200000
_DOM_BISECT_RTOL = 1e-12


def _ms_negative_lobe(regions, precursors, betas, chis, G: int, loop_time_s,
                      return_fraction: float, scale: float,
                      bc: tuple[str, str] = _REFLECTING) -> bool:
    """True when the multiple-shooting steady null state about the 1-group
    root `scale` has a resolved negative flux lobe: the re-judgment of a
    state whose single-shooting sign is unresolved (see the comment above).
    The flux is judged at the multiple-shooting nodes (_ms_steady_nodes:
    at most _MS_SEG cm apart, the region interfaces and both faces among
    them), every solve normalized at the node of the largest |flux| at
    `scale`. A computed state moves linearly with the offset of its scale
    from the multiple-shooting system's own singular point, and that term
    dominates where the true flux is far below its maximum (a root offset
    of 1e-14 gave flux values of -8.5e-15 of the maximum in the upstream
    reflector of a fundamental with precursors and an open inlet), so the
    sign is judged at both ends of a bracket scale*(1 -+ h) of the
    singular point: the first h of _SIGN_BRACKETS whose residuals
    ||big*y|| are both at least twice the residual at `scale` (the
    residual is V-shaped about the singular point, which then lies within
    about h/3 of `scale`). A node whose flux is negative at both ends by
    more than rho, _NULL_EST_FACTOR times the local roundoff (the
    difference from the solve with every segment halved at the same
    nodes, the largest of the node and its two neighbours), is a resolved
    negative lobe. False (no judgment) when no h brackets the singular
    point or a solve fails. A zero_flux face node (bc) is not judged by its
    flux, which the boundary row pins to zero, but by its outward slope
    (J_0 at the left face, -J_0 at the right, J = +D phi', normalized as the
    flux): a slope below -rho_J at both ends, rho_J the same layout
    roundoff of that slope (_NULL_EST_FACTOR times the difference of the
    two layouts), is a resolved negative lobe at the face."""
    def nodes(f: float, refine: int = 1):
        info: dict = {}
        y = _ms_steady_nodes(regions, precursors, betas, chis, G, loop_time_s,
                             return_fraction, f, info=info, refine=refine,
                             **_bckw(bc))['y']
        if y is None or not np.all(np.isfinite(y)):
            return None, None, None
        y = y[::refine]                             # refine 2: every other node
        return y[:, 0], np.array([y[0, 1], -y[-1, 1]]), info['residual']

    v, j, res = nodes(scale)
    v2, j2, _ = nodes(scale, refine=2)
    if v is None or v2 is None:
        return False
    p = int(np.argmax(np.abs(v)))
    if v[p] == 0 or v2[p] == 0:
        return False
    v, v2, j, j2 = (np.real(v/v[p]), np.real(v2/v2[p]), np.real(j/v[p]),
                    np.real(j2/v2[p]))
    d = np.abs(v-v2)
    rho = d.copy()
    rho[1:] = np.maximum(rho[1:], d[:-1])
    rho[:-1] = np.maximum(rho[:-1], d[1:])
    rho = np.maximum(_NULL_EST_FACTOR*rho, np.finfo(float).tiny)
    judged = np.ones(v.size, dtype=bool)           # flux nodes judged
    faces = np.zeros(2, dtype=bool)                # slopes judged (left, right)
    if bc[0] == 'zero_flux':
        judged[0], faces[0] = False, True
    if bc[1] == 'zero_flux':
        judged[-1], faces[1] = False, True
    rho_j = np.maximum(_NULL_EST_FACTOR*np.abs(j-j2), np.finfo(float).tiny)
    for h in _SIGN_BRACKETS:
        lo, jlo, res_lo = nodes(scale*(1.-h))
        hi, jhi, res_hi = nodes(scale*(1.+h))
        if lo is None or hi is None or lo[p] == 0 or hi[p] == 0:
            return False
        if min(res_lo, res_hi) >= 2.*res:
            jlo, jhi = np.real(jlo/lo[p]), np.real(jhi/hi[p])
            lo, hi = np.real(lo/lo[p]), np.real(hi/hi[p])
            return bool(np.any(((lo < -rho) & (hi < -rho))[judged])
                        or np.any(((jlo < -rho_j) & (jhi < -rho_j))[faces]))
    return False


def _opposite(a: float, b: float) -> bool:
    """a and b have strictly opposite signs. The det sign tests compare
    signs instead of testing a*b < 0: the product of two
    dets overflows on stiff slabs (a RuntimeWarning to the user; the sign
    survives as +-inf) and underflows to +-0 once |a*b| < ~5e-324, which
    hides a sign change (and makes two values of one sign look like a
    zero). NaN is never opposite, as with the product."""
    return (a < 0. < b) or (b < 0. < a)


def _brackets(a: float, b: float) -> bool:
    """det values a and b at the two ends of an interval bracket a root:
    opposite signs or a zero (a*b <= 0 without forming the product; see
    _opposite). False for NaN, as with the product; a zero against +-inf
    brackets (the product, 0*inf = NaN, did not, and bisection then moved
    away from the exact zero)."""
    return (a <= 0. <= b) or (b <= 0. <= a)


def _bisect_det(det_at, lo: float, hi: float, flo: float,
                width: float) -> tuple[float, float, float]:
    """Bisect the det bracket [lo, hi] (det(lo) = flo; det(lo) and det(hi)
    of opposite signs, or flo == 0, which converges to lo) to a width below
    `width`. Returns (0.5*(lo + hi), lo, hi) of the final bracket."""
    for _ in range(200):
        if hi-lo < width:
            break
        mid = 0.5*(lo+hi)
        fmid = det_at(mid)
        if _brackets(flo, fmid):
            hi = mid
        else:
            lo, flo = mid, fmid
    return 0.5*(lo+hi), lo, hi


def _grid_bracket_1g(det_at, nu_sf: float, sa0: float) -> tuple[float, float] | None:
    """The original 1-group bracket, in scales of the root medium's sigma_a
    sa0 (nu_sf > 0): det on 201 points of sigma_a in [0.4, 1]*nu_sf, scanned
    downward from nu_sf, plus the endpoint rule below. None when the grid
    shows no sign change."""
    grid = np.linspace(0.4*nu_sf, nu_sf, 201)
    dets = np.array([det_at(sa/sa0) for sa in grid])
    idx = None
    for i in range(len(grid)-1, 0, -1):
        if _opposite(dets[i-1], dets[i]):
            idx = i-1
            break
    # A fundamental AT the grid endpoint sigma_a = nu_sigma_f (the flat
    # mode, with no leakage and no precursor loss: no delayed neutrons, i.e.
    # no families or only zero-beta ones, or loop_time_s = 0 with
    # return_fraction = 1) is invisible to the scan above: det vanishes at
    # the endpoint (exactly, or as roundoff of either sign), and the scan
    # returns the next spatial mode nu_sigma_f - D*(pi/L)**2, or a higher
    # one once that mode shares the top grid cell (on a long slab the top
    # cell can hold the flat root plus modes 1 and 2, an odd count that
    # shows a sign change when the endpoint roundoff has the sign det takes
    # above the root, and its bracket bisects to mode 2). The endpoint root
    # is bracketed by [nu_sigma_f, nu_sigma_f*(1 + _CRIT_RTOL)] when det
    # changes sign there (or vanishes at nu_sigma_f), else by the window
    # nu_sigma_f*(1 -+ _CRIT_RTOL) whenever det changes sign across it,
    # whatever the scan found in the top grid cell. Such a window holds an
    # odd number of roots, and since no root lies above nu_sigma_f in a
    # uniform medium the largest root, the fundamental, is among them (the
    # only one unless the next mode also lies in the window, which takes
    # D*(pi/L)**2 below about _CRIT_RTOL*nu_sigma_f). A fundamental below
    # the window leaves no sign change across it and keeps the scan
    # bracket, its root unchanged. With regions the root medium need not be
    # the most reactive one: the grid can miss the fundamental, and the
    # caller's positivity test then hands over to _scan_1g.
    up = nu_sf*(1.+_CRIT_RTOL)
    d_up = det_at(up/sa0)
    if dets[-1] == 0. or _opposite(dets[-1], d_up):
        return grid[-1]/sa0, up/sa0
    if _opposite(det_at(nu_sf*(1.-_CRIT_RTOL)/sa0), d_up):
        return nu_sf*(1.-_CRIT_RTOL)/sa0, up/sa0
    if idx is None:
        return None
    return grid[idx]/sa0, grid[idx+1]/sa0


class _WalkRoot(float):
    """A common scale returned by _scan_1g's walk, as a float (equal, and
    of equal hash, to the plain double), carrying final_cell: the cell of
    the last pass the walk actually ran, relative to the upper bound (a
    pass the _SCAN_MAX_CELLS cap skips is not counted)."""
    final_cell: float


def _walk_root(f: float, final_cell: float) -> float:
    r = _WalkRoot(f)
    r.final_cell = float(final_cell)
    return r


def _scan_1g(det_at, classify, regions, beta_t: float, tol: float, sa0: float,
             length: float, refused: list, leaky: bool = False) -> float:
    """Common scale f of the 1-group fundamental by the bounded walk of the
    comment above. classify(f) judges a root's steady null state:
    'positive' (determined, every probe flux above the state's estimated
    error times its maximum: the fundamental), 'negative' (determined, a
    flux value below minus that, or a negative lobe that the
    multiple-shooting re-solve resolves: a higher mode, the fundamental
    lies above), 'unresolved' (determined, smallest flux within that error
    of zero, of either sign, and no lobe resolved by the re-solve) or
    'undetermined'. refused: [(f, class, upper end of its final bisection
    bracket)] for roots already judged and not accepted (the grid root).
    Returns the first positive root found, else the largest unresolved
    root when it is the largest root found (no negative or undetermined
    root above it; the walk sees a root only as a det sign change, so two
    roots closer than its final cell are found only when a cell edge of
    the final pass falls between them, see the comment above), else
    raises ValueError. leaky: a face leaks (zero_flux), so the
    slab balance gains the leakage term f*int sigma_a phi = int nu_sigma_f
    phi - (precursor loss) - (leakage) with leakage >= 0 and no bound of
    its own: the walk's lower bound is f = 0 (sigma_a = 0) instead of
    (1 - beta_T)*min(nu_sigma_f/sigma_a); the upper bound holds as is.
    The unresolved return is a _WalkRoot, its final_cell the walk's final
    cell (the 'above' message of _dominance_refusal prints it)."""
    for x0, x1, p in regions:
        if p['nu_sigma_f'][0] > 0 and p['sigma_a'][0] == 0:
            raise ValueError(
                'no positive-fundamental criticality root (1 group): region '
                f'[{x0:g}, {x1:g}] is fissile without absorption (nu_sigma_f > 0, '
                'sigma_a = 0), so the common scale has no upper bound to search '
                'below (the bound, the largest nu_sigma_f/sigma_a, needs '
                'sigma_a > 0 wherever nu_sigma_f > 0), and the grid over the '
                'root medium\'s sigma_a gave no positive fundamental')
    ratios = [float(p['nu_sigma_f'][0]/p['sigma_a'][0])
              for _, _, p in regions if p['sigma_a'][0] > 0]
    top = max(ratios)*(1.+_CRIT_RTOL)
    bottom = 0. if leaky else (1.-beta_t)*min(ratios)*(1.-_CRIT_RTOL)
    width = tol*max(ratios)
    found: dict = {'negative': [], 'unresolved': [], 'undetermined': []}
    known: list = []                # (f, class) of every root judged
    for f, cls, hi in refused:
        known.append((f, cls))
        found[cls].append(f)
        if cls != 'undetermined':   # the fundamental is this root or above it
            bottom = max(bottom, hi)
    step = _SCAN_CELL*top
    d_top = det_at(top)
    over_budget = False
    while True:
        n = int(np.ceil((top-bottom)/step))
        if n < 1:
            break
        if n > _SCAN_MAX_CELLS:
            over_budget = True
            break
        xs = top-step*np.arange(n+1)
        xs[-1] = bottom
        d_hi = d_top
        above = None
        found_undetermined = False
        for j in range(1, n+1):
            x = float(xs[j])
            d = det_at(x)
            if d == 0. or _opposite(d, d_hi):
                f, _, hi = _bisect_det(det_at, x, float(xs[j-1]), d, width)
                cls = next((c for k, c in known if abs(f-k) <= 4.*width), None)
                if cls is None:
                    cls = classify(f)
                    if cls == 'positive':
                        return f
                    known.append((f, cls))
                    found[cls].append(f)
                if cls == 'undetermined':
                    found_undetermined = True
                else:
                    above = hi
                    break
            # below an exact zero det takes the other sign (a simple root)
            d_hi = -d_hi if d == 0. else d
        # A pass that met an undetermined root above the first determined
        # one (or none) ends the walk: finer cells cannot judge the roots
        # that are unresolved there, the fundamental possibly among them.
        if found_undetermined:
            break
        if above is not None:
            bottom = above
        if step <= _CRIT_RTOL*top:
            break
        step /= _SCAN_REFINE
    higher, unresolved, undetermined = (found['negative'], found['unresolved'],
                                        found['undetermined'])
    # the cell of the last pass walked: the cap breaks after the step of the
    # skipped pass was already refined
    walked = step*_SCAN_REFINE if over_budget else step
    # An unresolved root is taken only as the largest root found: a higher
    # mode above it puts the fundamental higher still, and an undetermined
    # root above it can be the fundamental itself. Roots
    # closer together than the final cell are found only when a cell edge of
    # the final pass falls between them (37 of 101, 31 of 117
    # and 4 of 19 such pairs on three test sets); a higher mode below an
    # unfound pair is refused through its class, 'negative' once the
    # multiple-shooting re-solve resolves its lobes.
    if unresolved and all(max(unresolved) > max(c)
                          for c in (higher, undetermined) if c):
        return _walk_root(max(unresolved), walked/top)
    span = (f'{walked/top:.1e} (relative)' if not over_budget else
            f'{walked/top:.1e} (relative; {_SCAN_MAX_CELLS} cells a pass)')

    def undetermined_text(lead: str) -> str:
        return (f'{lead}{len(undetermined)} root(s) at sigma_a between '
                f'{min(undetermined)*sa0:.6g} and {max(undetermined)*sa0:.6g} '
                'have a numerically undetermined steady null state (estimated '
                f'flux-shape error above {_NULL_TOL:.0e} against a '
                f'multiple-shooting solve): L = {length:g} cm is beyond the '
                'numerically resolvable slab length for this material')

    def higher_text(lead: str) -> str:
        return (f'{lead}{len(higher)} root(s) up to sigma_a = '
                f'{max(higher)*sa0:.10g} have a determined steady null state '
                'with a negative flux lobe (higher spatial modes)')

    if undetermined and (not higher or max(undetermined) > max(higher)):
        # the largest roots found cannot be judged: the fundamental, the
        # largest root, is among them or not separated from them
        parts = [undetermined_text('the largest roots found are not resolved: ')]
        if higher:
            parts.append(higher_text('below them, '))
    elif higher:
        parts = [higher_text('')+': the fundamental, the largest root, lies '
                 f'above them, below sigma_a = {top*sa0:.10g}, but was not '
                 f'separated from another root at a scan cell of {span}']
        if undetermined:
            parts.append(undetermined_text('below them, '))
    else:
        parts = ['no root of det for the root medium\'s sigma_a in '
                 f'[{bottom*sa0:.10g}, {top*sa0:.10g}], the bounds of the '
                 f'fundamental, down to a scan cell of {span}']
    if unresolved:
        # not returned: an undetermined root or a higher mode lies above
        parts.append(f'{len(unresolved)} root(s) up to sigma_a = '
                     f'{max(unresolved)*sa0:.10g}, below the largest root found, '
                     'have a determined steady null state whose flux sign is not '
                     'resolved (smallest flux within the state\'s estimated error '
                     'of zero, and no negative lobe resolved by a multiple-shooting '
                     're-solve): such a root is taken as the fundamental only when '
                     'no undetermined root or higher mode lies above it')
    raise ValueError('no positive-fundamental criticality root (1 group): '
                     + '; '.join(parts))


def _fv_weights(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(exp(-a), w0(a), w1(a)) per interval, a = lambda*h/u: the exact
    precursor integral across one interval of a flux linear on it,
    C(x + h) = exp(-a) C(x) + (beta nu_sigma_f h/u)(w0 phi(x) + w1 phi(x + h)),
    w0 = (1 - e^{-a} - a e^{-a})/a^2 (upstream node), w1 = (a - 1 +
    e^{-a})/a^2 (downstream node), both positive; for a < 1e-3 their
    series to a^3 (the closed forms cancel there)."""
    a = np.asarray(a, dtype=float)
    e = np.exp(-a)
    w0 = 0.5-a/3.+a*a/8.-a**3/30.
    w1 = 0.5-a/6.+a*a/24.-a**3/120.
    big = a >= 1e-3
    ab, eb, em1 = a[big], e[big], np.expm1(-a[big])
    w0[big] = (-em1-ab*eb)/ab**2
    w1[big] = (ab+em1)/ab**2
    return e, w0, w1


def _fv_counts(reg, length: float, top: float) -> list[int]:
    """Level-0 interval count per region (equal intervals; every region
    boundary a node): max(4, ceil(_DOM_NODES*l_r/L), ceil(_DOM_PER_LD*l_r*
    sqrt(top*sigma_a,r/D_r))), the last term only where sigma_a,r > 0 (at
    least _DOM_PER_LD intervals per diffusion length at the largest scale
    searched)."""
    counts = []
    for x0, x1, p in reg:
        span = x1-x0
        m = max(4, int(np.ceil(_DOM_NODES*span/length)))
        sa = float(p['sigma_a'][0])
        if sa > 0:
            m = max(m, int(np.ceil(_DOM_PER_LD*span*np.sqrt(top*sa/float(p['D'][0])))))
        counts.append(m)
    return counts


def _fv_pencil(reg, precursors, betas, chis, loop_time_s, return_fraction: float,
               counts: list[int],
               bc: tuple[str, str] = _REFLECTING) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """(K, S) of the vertex-centred finite-volume pencil M(f) = K + f*S of
    the steady 1-group problem, every region's sigma_a scaled by f (see the
    comment above _DOM_TOL). counts: intervals per region. Unknowns
    interleaved per node k = 0..N: (phi_k, C_1,k, ..., C_C,k); a zero_flux
    face removes its node's phi (phi = 0 there). Lumped node volumes
    (w V)_k = (w_{k-1} h_{k-1} + w_k h_k)/2, coefficients constant per
    interval. Flux row k: 3-point -(D phi')' (reflecting faces natural),
    + f (sigma_a V)_k phi_k (S), - (1 - beta_T)(nu_sigma_f V)_k phi_k,
    - sum_i chi_i lambda_i V_k C_i,k. Row of C_i,k+1 (flow along +x):
    C_i,k+1 - e^{-a} C_i,k - (beta_i nu_sigma_f h_k/u)(w0 phi_k +
    w1 phi_k+1) (_fv_weights). Row of C_i,0 (inlet): C_i,0 - H_i C_i,N, H_i
    = loop_transfer(0, lambda_i, loop_time_s, return_fraction), 0 for an
    open inlet. Every off-diagonal entry is <= 0 (a Z-matrix) and S >= 0 is
    diagonal (sigma_a V on the flux rows)."""
    h = np.concatenate([np.diff(np.linspace(x0, x1, m+1))
                        for (x0, x1, _), m in zip(reg, counts)])

    def per_interval(name: str) -> np.ndarray:
        return np.concatenate([np.full(m, float(p[name][0]))
                               for (_, _, p), m in zip(reg, counts)])

    D, sa, nsf = per_interval('D'), per_interval('sigma_a'), per_interval('nu_sigma_f')
    u = float(reg[0][2]['u'])
    N = h.size
    nb = 1+len(precursors)

    def volume(w: np.ndarray) -> np.ndarray:
        out = np.zeros(N+1)
        out[:-1] += 0.5*w*h
        out[1:] += 0.5*w*h
        return out

    V, Vsa, Vnsf = volume(np.ones(N)), volume(sa), volume(nsf)
    beta_t = float(betas[:, 0].sum())
    ph = nb*np.arange(N+1)
    c = D/h
    rows = [ph[:-1], ph[1:], ph[:-1], ph[1:], ph]
    cols = [ph[:-1], ph[1:], ph[1:], ph[:-1], ph]
    vals = [c, c, -c, -c, -(1.-beta_t)*Vnsf]
    for i, q in enumerate(precursors):
        lam = float(q['lambda'])
        ci = ph+1+i
        rows.append(ph)
        cols.append(ci)
        vals.append(-float(chis[i, 0])*lam*V)
        e, w0, w1 = _fv_weights(lam*h/u)
        g = float(betas[i, 0])*nsf*h/u
        rows += [ci[1:], ci[1:], ci[1:], ci[1:]]
        cols += [ci[1:], ci[:-1], ph[:-1], ph[1:]]
        vals += [np.ones(N), -e, -g*w0, -g*w1]
        hl = 0. if loop_time_s is None else float(np.real(loop_transfer(
            0., lam, loop_time_s, return_fraction)))
        rows += [ci[:1], ci[:1]]
        cols += [ci[:1], ci[-1:]]
        vals += [np.ones(1), np.array([-hl])]
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    keep = np.ones(nb*(N+1), dtype=bool)
    if bc[0] == 'zero_flux':
        keep[ph[0]] = False
    if bc[1] == 'zero_flux':
        keep[ph[-1]] = False
    new = np.cumsum(keep)-1
    n = int(keep.sum())
    sel = keep[rows] & keep[cols]
    K = sp.csc_matrix((vals[sel], (new[rows[sel]], new[cols[sel]])), shape=(n, n))
    fl = keep[ph]
    S = sp.csc_matrix((Vsa[fl], (new[ph[fl]], new[ph[fl]])), shape=(n, n))
    return K, S


def _fv_m_matrix(K, S, f: float) -> bool:
    """True when M = K + f*S (K a Z-matrix, S a nonnegative diagonal) is a
    nonsingular M-matrix: every pivot of its LU factorization without
    pivoting in the natural order is > 0 (its leading principal minors are
    positive). SuperLU with the natural column order and diagonal pivots
    (diag_pivot_thresh = 0: the diagonal is taken whenever it is nonzero);
    a row or column permutation (a zero pivot met) or an exactly singular
    factor (RuntimeError) gives False."""
    m = sp.csc_matrix(K+float(f)*S)
    try:
        lu = splu(m, permc_spec='NATURAL', diag_pivot_thresh=0.0)
    except RuntimeError:
        return False
    ident = np.arange(m.shape[0])
    if not (np.array_equal(lu.perm_r, ident) and np.array_equal(lu.perm_c, ident)):
        return False
    return bool(np.all(lu.U.diagonal() > 0.))


def _fv_perron_root(K, S, top: float) -> float | None:
    """The pencil's Perron root f_h (M(f) a nonsingular M-matrix exactly for
    f > f_h) by bisection of _fv_m_matrix over [0, top*(1 + _DOM_TOL)] to a
    width <= _DOM_BISECT_RTOL*top; None when the predicate is not False at
    0 and True at the upper end (no discrete root in the bracket)."""
    lo, hi = 0., top*(1.+_DOM_TOL)
    if _fv_m_matrix(K, S, lo) or not _fv_m_matrix(K, S, hi):
        return None
    while hi-lo > _DOM_BISECT_RTOL*top:
        mid = 0.5*(lo+hi)
        if _fv_m_matrix(K, S, mid):
            hi = mid
        else:
            lo = mid
    return 0.5*(lo+hi)


def _fv_perron_scale_1g(medium: dict, precursors: list[dict], length: float,
                        loop_time_s: float | None, return_fraction: float,
                        regions=None, left: str = 'reflecting',
                        right: str = 'reflecting') -> dict:
    """Independent finite-volume estimate of the 1-group fundamental's common
    sigma_a scale f* (every region's sigma_a times f; the scale of
    critical_sigma_a's 1-group scan): the Perron root of the vertex-centred
    pencil of _fv_pencil on level 0 (_fv_counts) and levels k = 1, 2, ...
    (every interval halved k times), Richardson-extrapolated (see the
    comment above _DOM_TOL). Same arguments and validation as
    critical_sigma_a; one group only (else ValueError).

    Returns dict(scale=f_R = (4 f_k - f_{k-1})/3, mesh_difference=e_k =
    |f_k - f_{k-1}|/top, top=the scan's upper bound max(nu_sigma_f/sigma_a)
    *(1 + _CRIT_RTOL), levels=k, scales=[f_0, ..., f_k], unknowns=on the
    finest mesh used), at the first k >= 1 with e_k <= _DOM_RES. Raises
    ValueError ("unresolved") when no level up to _DOM_HALVINGS gets there,
    a level needs more than _DOM_MAX_UNKNOWNS unknowns, a level's pencil has
    no Perron root in [0, top*(1 + _DOM_TOL)] or is not a Z-matrix (the
    M-matrix criterion does not apply), or a fissile region does not absorb
    (no upper bound). The precursors are checked first, as in
    critical_sigma_a (operators.check_precursors: a negative beta, a
    non-positive decay constant or a delayed fraction of one or more raises
    ValueError before any pencil is built)."""
    bc = _expm_bc(left, right)
    check_precursors(precursors)
    p = _group_arrays(medium)
    if p['G'] != 1:
        raise ValueError('the finite-volume dominance check is 1-group only '
                         f'(the medium has {p["G"]} groups)')
    betas, chis = _precursor_arrays(precursors, 1)
    reg = _region_tables(regions, length, 1, medium)
    _require_fission(reg)
    _absorbing_groups(p, reg)
    if p['u'] <= 0:
        raise ValueError('flowing reference requires positive velocity; for u = 0 use '
                         'msrnoise.uzero, or operators and reference for the one-group '
                         'stagnant problem')
    sa0 = float(p['sigma_a'][0])
    lead = 'the finite-volume dominance check is not resolved: '
    for x0, x1, q in reg:
        if q['nu_sigma_f'][0] > 0 and q['sigma_a'][0] == 0:
            raise ValueError(lead+f'region [{x0:g}, {x1:g}] is fissile without '
                             'absorption, so the common scale has no upper bound')
    ratios = [float(q['nu_sigma_f'][0]/q['sigma_a'][0])
              for _, _, q in reg if q['sigma_a'][0] > 0]
    top = max(ratios)*(1.+_CRIT_RTOL)
    counts0 = _fv_counts(reg, length, top)
    nb = 1+len(precursors)
    faces = sum(b == 'zero_flux' for b in bc)
    scales: list = []
    unknowns = 0
    e = None
    for k in range(_DOM_HALVINGS+1):
        counts = [m*2**k for m in counts0]
        n = nb*(sum(counts)+1)-faces
        if n > _DOM_MAX_UNKNOWNS:
            raise ValueError(lead+f'its level-{k} mesh needs {n} unknowns, above '
                             f'the cap of {_DOM_MAX_UNKNOWNS}'
                             + ('' if e is None else
                                f' (mesh difference {e:.1e} at level {k-1}, above '
                                f'{_DOM_RES:.1e})'))
        K, S = _fv_pencil(reg, precursors, betas, chis, loop_time_s,
                          return_fraction, counts, bc)
        coo = K.tocoo()
        if np.any(coo.data[coo.row != coo.col] > 0.):
            raise ValueError(lead+'its pencil is not a Z-matrix (a negative '
                             'precursor beta or decay constant), so the '
                             'M-matrix criterion of its Perron root does not apply')
        f = _fv_perron_root(K, S, top)
        if f is None:
            raise ValueError(lead+f'its level-{k} pencil ({n} unknowns) has no '
                             'Perron root for sigma_a in '
                             f'[0, {top*(1.+_DOM_TOL)*sa0:.10g}]')
        scales.append(f)
        unknowns = n
        if k >= 1:
            e = abs(f-scales[-2])/top
            if e <= _DOM_RES:
                return dict(scale=(4.*f-scales[-2])/3., mesh_difference=e, top=top,
                            levels=k, scales=scales, unknowns=unknowns)
    raise ValueError(lead+f'the estimates at levels {_DOM_HALVINGS-1} and '
                     f'{_DOM_HALVINGS} (sigma_a = {scales[-2]*sa0:.10g} and '
                     f'{scales[-1]*sa0:.10g}) differ by {e:.1e} of the upper bound, '
                     f'above {_DOM_RES:.1e}, after {_DOM_HALVINGS} halvings')


def _uncapped_final_cell() -> float:
    """The final cell of a walk that runs every pass (no _SCAN_MAX_CELLS
    cap, no undetermined root), relative to the upper bound: _SCAN_CELL
    refined by _SCAN_REFINE until it is at most _CRIT_RTOL (5.9e-6)."""
    c = _SCAN_CELL
    while c > _CRIT_RTOL:
        c /= _SCAN_REFINE
    return c


def _dominance_refusal(f_r: float, sa0: float, res: dict | None,
                       reason: str | None = None, *,
                       final_cell: float | None = None) -> str | None:
    """critical_sigma_a's decision on its 1-group unresolved return f_r (a
    common scale; sa0 the root medium's sigma_a) against the finite-volume
    check res (_fv_perron_scale_1g's dict; None when it raised, with its
    message as reason): None to accept (resolved, |f_r - f_R| <=
    _DOM_TOL*top), else the ValueError message: 'above' (f_R - f_r >
    _DOM_TOL*top), 'below' (f_r - f_R > _DOM_TOL*top) or 'unresolved' (no
    estimate, or a mesh difference above _DOM_RES). Offsets are relative to
    the scan's upper bound top. final_cell: the walk's final cell relative
    to top (_scan_1g's record), printed by the 'above' message; None is the
    final cell of a walk that runs every pass (_uncapped_final_cell)."""
    if final_cell is None:
        final_cell = _uncapped_final_cell()
    head = ('no positive-fundamental criticality root (1 group): the largest '
            f'root found, sigma_a = {f_r*sa0:.10g}, has a determined steady null '
            'state whose flux sign is not resolved (smallest flux within the '
            "state's estimated error of zero, and no negative lobe resolved by a "
            'multiple-shooting re-solve); an independent finite-volume estimate '
            'of the fundamental (the Perron root of a vertex-centred '
            'discretization of the same steady problem, tolerance '
            f'{_DOM_TOL:.0e} of the upper bound)')
    if res is not None and not res['mesh_difference'] <= _DOM_RES:
        reason = (f'its mesh difference {res["mesh_difference"]:.1e} of the upper '
                  f'bound exceeds {_DOM_RES:.1e}')
    if res is None or reason is not None:
        return (head+' gives none: the independent check could not be resolved: '
                f'not confirmed as the fundamental ({reason})')
    top, f_fv, e = res['top'], res['scale'], res['mesh_difference']
    d = f_fv-f_r
    if abs(d) <= _DOM_TOL*top:
        return None
    est = (f' puts it at sigma_a = {f_fv*sa0:.10g}, offset {d/top:.1e} from the '
           f'root found (relative to the upper bound sigma_a = {top*sa0:.10g}; '
           f'mesh difference {e:.1e})')
    if d > _DOM_TOL*top:
        return (head+est+': a root lies above: the fundamental is not separated '
                '(the walk finds a root only as a det sign change, and two roots '
                'closer than its final cell of '
                f'{final_cell:.1e} (relative) can show none), '
                'so the root found is a lower mode')
    if -d > _DOM_TOL*top:
        return (head+est+': the largest root found lies above the discrete '
                'fundamental: not confirmed as the fundamental')
    return (head+est+': the independent check could not be resolved: not '
            'confirmed as the fundamental (the offset is not a number)')


# ---------------------------------------------------------------------------
# multiple-shooting steady path (opt-in, G >= 2)
# ---------------------------------------------------------------------------
#
# The default steady path (steady='single_shooting') builds the multigroup
# critical state by single shooting: the scan bisects the det of the
# single-shooting boundary system and judges the single-shooting null state
# against a multiple-shooting re-solve (_NULL_TOL), and the references
# return single-shooting cell averages. Both amplify roundoff like
# exp(rate*L), rate the fastest spatial rate of the transient modes, so on
# long or stiff multigroup slabs every root is refused as undetermined. The
# two-group MSR media of Jonsson & Pazsit (ANE 38:1238, 2011; zero flux at
# the extrapolated faces) span e^30 (thorium, 300 cm), e^142 (BWR,
# 365.76 cm) and e^220 (fast, 300 cm), and the default multigroup scan finds
# no determined root on any of them. The
# opt-in path steady='multiple_shooting' (a keyword;
# the default path is unchanged bit for bit) takes every steady quantity
# from the multiple-shooting system of _ms_steady_system, whose blocks grow
# roundoff by at most exp(_MS_GROWTH) however long or stiff the slab:
# * root: the default multigroup grid (common sigma_a factors 0.25 to 4,
#   1501 points) is walked DOWN from 4 on the sign of the multiple-shooting
#   det (_ms_det_sign; mathematically the single-shooting det up to a
#   constant sign, see the comment above _MS_ROOT_RTOL); a strict sign
#   change between neighbouring grid factors is bisected by _ms_root to
#   _MS_ROOT_RTOL, a grid factor whose sign is exactly 0 is a root itself,
#   and a sign that cannot be computed (NaN: the layout gives up or a pivot
#   is not finite) is a refusal (ValueError);
# * determinacy: the root's steady state is solved twice by multiple
#   shooting, with the layout of _ms_layout (refine 1, the state used) and
#   with every segment halved (refine 2, whose roundoff differs), and the
#   two are compared PER GROUP at the 401 probe points (_shape_discrepancy:
#   one common normalization per solve, at the largest refine-1 |flux|, then
#   each group's largest difference over that group's own refine-2
#   maximum, worst group); the estimate err is _NULL_EST_FACTOR times that,
#   the rule of the propagating reference's check, and err above _NULL_TOL
#   (or not finite) is undetermined;
# * positivity: the refine-1 state, oriented and scaled by its entry of
#   largest |flux| over all groups, is positive when in EVERY group the
#   interior probe flux exceeds err times that group's own largest |flux|
#   and, on a zero_flux face, the outward slope (J_g(0) at the left face,
#   -J_g(L) at the right, J = +D phi', at the face probes) exceeds err
#   times that group's largest |J|; the probe 1e-12 cm from a zero_flux
#   face, where the flux is pinned to zero and its sign is roundoff, is not
#   judged (_interior). A computed sign counts only beyond the state's own
#   estimated error, as in the 1-group certification; a fast-only test
#   would accept an energy mode with a negative thermal flux, and a margin
#   from one maximum over all groups would hold a thermal group far below
#   the fast one only to the fast group's accuracy;
# * selection: the first root met walking down that is determined and
#   positive is the fundamental (the largest positive root, the multigroup
#   rule); a determined root that is not positive is recorded and skipped
#   (a higher spatial or energy mode; physically none lies above the
#   fundamental); an undetermined root met first makes the scan raise
#   ValueError (it can be the fundamental, so no root below it is
#   returned), and so does a walk that finds no positive root;
# * references (static_reference_cell_averages and the steady checks of
#   propagating_reference_cell_averages): the criticality test is the
#   multiple-shooting det's sign change (or zero) across sigma_a*(1 -+
#   _CRIT_RTOL); the root bracket is _resolved_root's, as on the default
#   path (None for a supplied sigma_a without root_bracket); the state is
#   the refine-1 multiple-shooting state at sigma_a (the static reference's
#   cell averages by _ms_cells, normalized to unit fission production), its
#   estimate the refine-1 vs refine-2 discrepancy, refine 2 at the check
#   root (_check_factor), over the probe points, the sampled cells and any
#   requested points (static x), and positivity the scan's rule with that
#   estimate. The propagating reference's response solve and its own
#   refine-2 check are multiple shooting on both paths and unchanged.
# harmonic_reference_cell_averages has no such path (its dynamic solve is
# single shooting) and refuses the keyword; one group keeps its own scan
# (grid, walk, certification and the dominance check), and every function
# refuses the keyword for G = 1. The scan's bisection width is
# _MS_ROOT_RTOL (critical_sigma_a's tol is the single-shooting scans').
# Cost: one sparse LU of the multiple-shooting system (n*(segments + 1)
# unknowns) per grid factor walked and per bisection step, two
# multiple-shooting solves and 802 small expms per judged root.
#
# Reach (large u is refused): at
# large salt speed the multiple-shooting steady system keeps the precursor
# balance only in its last digits. Its precursor rows C' = (beta nu_sigma_f
# phi - lambda C)/u enter each segment transition expm(A_r h_r) as small
# deviations from O(1) entries (1 - E_CC ~ lambda h/u, E_Cphi ~ beta
# nu_sigma_f h/u), and the loop row C(0) - r exp(-lambda tau_L) C(L) = 0 as
# 1 - r exp(-lambda tau_L). The smallest singular value of the system then
# falls like 1/u (probes on the Jonsson & Pazsit media: constant
# sigma_min u/lambda from u = 1e5 cm/s; rescaling only the precursor rows
# removes it, so it is not segment growth, which stays <= exp(_MS_GROWTH)).
# The governing quantity is the fraction of a family's precursors lost per
# circuit, core transit included:
#     loss_i = 1 - r exp(-lambda_i (tau_L + L/u))
# (-expm1(log r - lambda_i (tau_L + L/u)); 1 for an open inlet or r = 0),
# for EVERY family (one with beta = 0 included: its C is zero physically
# but the computed state still carries a spurious level), and the bound
#     q = eps/min_i loss_i       (eps the double epsilon; q = eps without
#                                 families)
# governs the errors at the computed root: the root ~ c_f q, the fluxes,
# and above all the precursor density, which absorbs the root's offset as a
# uniform level (delta_C/C ~ 1.4-1.8 delta_f T/(beta L), T = u tau_L + L
# the circuit length). On 39 recirculating probe circuits
# (loop lengths 0, 400 and 4000 cm, u = 1e5-1e10 cm/s) the precursor
# density was off by at most 2.17e5 q, the fluxes 294 q, the root 38 q and
# the estimate (fluxes only) 764 q. The estimate (refine 1 vs refine 2 at
# one sigma_a, flux rows) sees neither the root's offset nor the precursor
# level it induces, so it cannot flag the loss: beyond the reach the det
# sign near the root is roundoff, and before this guard the path returned
# roots off by up to 0.7 relative, some accepted by the static reference
# with estimates of 1e-5 to 1e-4 (every such case had q >= 5.5e-7;
# probes at u = 1e11-1e15 cm/s). Hence every entry point
# of this path refuses (ValueError, _ms_reach_guard) when q > _MS_REACH_Q
# = 1e-9, before any det, LU or solve and for a supplied sigma_a too
# (with or without root_bracket): the target is _NULL_TOL on the precursor
# density, 1e-3/c_C with c_C = 2.17e5 rounded up to 1e6
# (all probed circuits). At q = 1e-9 the probed set gives precursor
# densities within 2.2e-4, fluxes 2.9e-7 and roots 3.8e-8. On the Jonsson-Pazsit
# circuits (tau_L = 400 cm/u, r = 1) the largest accepted speeds are
# 2.0460e8 (thorium), 2.9176e8 (BWR) and 2.7112e8 cm/s (fast). The decision
# is a closed form of the inputs (no BLAS), the same on every OpenBLAS
# kernel and thread count. Limits: the constants are measured on the
# probed set only; the estimate stays flux-only; with an
# open inlet or r < 1 the small in-core precursor density (O(1/u) of the
# flux) carries the flux's absolute roundoff, so its error relative to
# its own maximum grows like u while root and fluxes stay at roundoff
# (not guarded); the default path (point_source_response and
# green_function included, which follow the same large-u law) is not
# guarded.
STEADY_PATHS = ('single_shooting', 'multiple_shooting')
_MS_REACH_Q = 1e-9
_MS_REACH_QC = 1e-5
# Precursor reach: the precursor density is the
# component above that absorbs the root's offset, and its error carries the
# extra factor T/(beta_T L):
#     Q_C = q T/(beta_T L),   beta_T = min over fissile groups h with
#                               B_h = sum_i beta_ih > 0 of B_h
# (a group is fissile when nu_sigma_f,h > 0 in some region table;
# `_precursor_arrays`' betas), Q_C = 0 (not applicable) for an open inlet
# (loop_time_s None), return_fraction 0, no family, or no fissile group
# with B_h > 0. So delta_C/C <= k_C Q_C with k_C = 100: the measured
# factor 68.4 (delta_C/C ~ 1.4-1.8 delta_f T/(beta L) with delta_f
# <= 38 q) rounded up to the next power of ten, as c_C was
# rounded from 2.17e5 to 1e6. The threshold _NULL_TOL/k_C keeps the target
# above, _NULL_TOL on the precursor density; the alternative 1e-4 accepts
# two of the test rows (errors 1.9e-4 and 1.9e-5).
# Scope: the two references below only (`static_reference_cell_averages`,
# `propagating_reference_cell_averages`). Not `critical_sigma_a` or
# `critical_nu_sigma_f`: their root is not at risk (a
# counterexample, a precursor density wrong by 8.56e-3 inside the reach,
# had root 1.6e-9 and fluxes 2.5e-9 off). Every call of a reference on
# this path raises ValueError (`_ms_precursor_reach_guard`) when
# Q_C > _MS_REACH_QC = 1e-5, exactly 1e-5 accepted (the reach guard
# above's inclusive rule), before any det, LU or solve, a supplied
# sigma_a included (with or without root_bracket), named after the
# calling reference. Float64 in the order (q, then q T, then
# /(beta_T L)); no BLAS, so the decision is the same on every OpenBLAS
# kernel and thread count. Limits: the law's constants are measured on
# the probed set only; the estimate stays flux-only; the
# small-C regimes of the reach above (open inlet or r < 1)
# and the default path stay documented and
# unguarded.


def _steady_arg(steady) -> str:
    """The steady keyword, validated: one of STEADY_PATHS (ValueError
    otherwise, a value that is not a str included)."""
    if not (isinstance(steady, str) and steady in STEADY_PATHS):
        raise ValueError(f'steady must be one of {STEADY_PATHS} (got {steady!r})')
    return steady


def _ms_multigroup_only(G: int, name: str) -> None:
    """ValueError for one group under steady='multiple_shooting' (a
    multigroup path; the 1-group scan is the default path's)."""
    if G < 2:
        raise ValueError(
            f"{name}: steady='multiple_shooting' is the multigroup (G >= 2) "
            "steady path; one group uses the default steady='single_shooting' "
            '(the 1-group criticality scan with its certification and its '
            'independent dominance check)')


def _ms_reach_bound(u: float, lambdas, length: float, loop_time_s,
                    return_fraction: float) -> float:
    """The reach bound q = eps/min_i loss_i of the multiple-shooting steady
    path (see the comment above STEADY_PATHS), eps = np.finfo(float).eps:
    loss_i = -expm1(log(r) - lambda_i (tau_L + L/u)), the fraction of
    family i lost per circuit (r = return_fraction, tau_L = loop_time_s,
    L = length, u > 0 the salt speed), 1 for an open inlet (loop_time_s
    None) or r = 0; q = eps without families, inf when a loss is not
    positive. Pure: inputs are not validated (_ms_reach_guard does)."""
    eps = float(np.finfo(float).eps)
    losses = []
    for lam in lambdas:
        r = float(return_fraction)
        if loop_time_s is None or r == 0.:
            losses.append(1.)
        else:
            losses.append(-float(np.expm1(np.log(r)-float(lam)*(
                float(loop_time_s)+float(length)/float(u)))))
    if not losses:
        return eps
    worst = min(losses)
    return eps/worst if worst > 0. else float('inf')


def _ms_reach_guard(name: str, u: float, precursors: list[dict], length: float,
                    loop_time_s, return_fraction: float) -> None:
    """ValueError when the multiple-shooting steady path is beyond its
    reach: _ms_reach_bound > _MS_REACH_Q (see the comment above
    STEADY_PATHS). With a loop, loop_transfer validates every family's
    lambda, loop_time_s and return_fraction first (its own ValueError); a
    non-finite or non-positive u is left to _a_matrix's refusal. No det,
    LU or solve runs here."""
    u = float(u)
    if not (np.isfinite(u) and u > 0.):
        return
    lambdas = [float(p['lambda']) for p in precursors]
    if loop_time_s is not None:
        for lam in lambdas:
            loop_transfer(0., lam, loop_time_s, return_fraction)
    q = _ms_reach_bound(u, lambdas, length, loop_time_s, return_fraction)
    if not q > _MS_REACH_Q:
        return
    per = [_ms_reach_bound(u, [lam], length, loop_time_s, return_fraction)
           for lam in lambdas]
    i = int(np.argmax(per))
    eps = float(np.finfo(float).eps)
    loss = eps/per[i]
    raise ValueError(
        f"{name} (steady='multiple_shooting'): beyond the reach of the "
        f'multiple-shooting steady path: precursor family {i} (lambda = '
        f'{lambdas[i]:.6g} /s) loses only {loss:.3e} of its precursors per '
        f'circuit (u = {u:.6g} cm/s, loop_time_s = {float(loop_time_s):.6g} s, '
        f'return_fraction = {float(return_fraction):.6g}, L = {float(length):.6g} '
        'cm: loss = 1 - r exp(-lambda (loop_time_s + L/u))), so the steady '
        'system carries the precursor balance in its last digits; the bound '
        f'eps/loss = {q:.2e} exceeds {_MS_REACH_Q:.0e} (root, state and '
        'precursor density not resolved; the estimate does not see it): '
        'refused')


def _ms_precursor_reach_bound(u: float, lambdas, length: float, loop_time_s,
                              return_fraction: float,
                              beta_T: float | None) -> float:
    """The precursor reach bound Q_C = q T/(beta_T L) of the
    multiple-shooting steady path (see the comment above STEADY_PATHS):
    q is the module attribute _ms_reach_bound's bound (every family's
    lambda, beta = 0 included; so a monkeypatched bound sees one q in
    both guards), T = u loop_time_s + L the circuit length (cm), L =
    length, beta_T the given smallest total delayed fraction of a fissile
    group (None = no fissile group with B_h > 0). Q_C = 0 (not applicable)
    for an open inlet (loop_time_s None), return_fraction 0, no family,
    or beta_T None. Evaluated in float64 in that order (q, then q T, then
    /(beta_T L)); no BLAS, so the value is the same on every OpenBLAS
    kernel and thread count. A u that is not finite or not positive is
    left to _a_matrix's refusal, as in _ms_reach_guard. Pure; inputs are
    not validated (_ms_precursor_reach_guard is)."""
    if loop_time_s is None or float(return_fraction) == 0. or not lambdas \
            or beta_T is None:
        return 0.
    q = float(_ms_reach_bound(u, lambdas, length, loop_time_s,
                              return_fraction))
    T = float(u)*float(loop_time_s) + float(length)
    return q*T/(float(beta_T)*float(length))


def _ms_precursor_reach_guard(name: str, u: float, precursors: list[dict],
                              length: float, loop_time_s,
                              return_fraction: float, betas: np.ndarray,
                              reg: list[tuple]) -> None:
    """ValueError when the precursor density is beyond the reach of the
    multiple-shooting steady path: _ms_precursor_reach_bound >
    _MS_REACH_QC (exactly equal accepted; see the comment above
    STEADY_PATHS). beta_T is the smallest total delayed fraction
    B_h = sum_i beta_ih (the `_precursor_arrays` betas) of a fissile group
    h, fissile when nu_sigma_f,h > 0 in some region table `reg` (the root
    medium when there are no regions); no fissile group with B_h > 0, an
    open inlet, return_fraction 0, or no family give Q_C = 0 and return
    here. The q of the message is the same module attribute
    _ms_reach_bound the reach guard uses (one q under a monkeypatched
    bound). No det, LU or solve runs here; no BLAS, so the decision is
    the same on every OpenBLAS kernel and thread count."""
    u = float(u)
    if not (np.isfinite(u) and u > 0.):
        return
    if loop_time_s is None or float(return_fraction) == 0. or not precursors:
        return
    fissile = [int(h) for h in range(betas.shape[1])
               if any(params['nu_sigma_f'][h] > 0. for _, _, params in reg)]
    bts = [float(betas[:, h].sum()) for h in fissile
           if float(betas[:, h].sum()) > 0.]
    if not bts:
        return
    bt = min(bts)
    lambdas = [float(prec['lambda']) for prec in precursors]
    q = float(_ms_reach_bound(u, lambdas, length, loop_time_s,
                              return_fraction))
    qc = float(_ms_precursor_reach_bound(u, lambdas, length, loop_time_s,
                                         return_fraction, bt))
    if not qc > _MS_REACH_QC:
        return
    T = float(u)*float(loop_time_s) + float(length)
    raise ValueError(
        f"{name} (steady='multiple_shooting'): the precursor density is "
        'beyond the reach of the multiple-shooting steady path: '
        f'q T/(beta_T L) = {qc:.2e} exceeds {_MS_REACH_QC:.0e} (q = '
        f'eps/min_i loss_i = {q:.2e}; circuit T = u loop_time_s + L = '
        f'{T:.6g} cm; L = {float(length):.6g} cm; beta_T = {bt:.6g}, the '
        'smallest total delayed fraction of a fissile group): the root\'s '
        'offset reaches the precursor density amplified by T/(beta_T L), '
        'and the error estimate (flux rows only) does not see it: '
        'refused')


def _ms_steady_pair(regions, precursors, betas, chis, G: int, loop_time_s,
                    return_fraction: float, scale, check_scale, length: float,
                    bc: tuple[str, str], cells=None, xs=None) -> dict:
    """The multiple-shooting steady state at scale (refine 1, the state
    used; _ms_steady_nodes) and its estimated error against the solve with
    every segment halved (refine 2) at check_scale (see the comment above
    STEADY_PATHS). Returns dict(ms, probe, err): ms the refine-1
    _ms_steady_nodes dict, probe its (401, 2G+C) states at the probe points
    (_probe_x; None when a solve failed), err = _NULL_EST_FACTOR times the
    per-group _shape_discrepancy of the two solves' flux rows stacked over
    the 401 probe points, the cells ((x_left, width) pairs, each inside one
    region) if given and the points xs if given; inf when either solve
    fails or a value is not finite."""
    flux = [2*g for g in range(G)]
    probe = _probe_x(length)
    one = _ms_steady_nodes(regions, precursors, betas, chis, G, loop_time_s,
                           return_fraction, scale, **_bckw(bc))
    two = _ms_steady_nodes(regions, precursors, betas, chis, G, loop_time_s,
                           return_fraction, check_scale, refine=2, **_bckw(bc))
    out = dict(ms=one, probe=None, err=float('inf'))
    if one['y'] is None or two['y'] is None:
        return out
    st = _ms_points(one['segs'], one['amat'], one['y'], probe)
    a = [st[:, flux]]
    b = [_ms_points(two['segs'], two['amat'], two['y'], probe)[:, flux]]
    if cells is not None and len(cells):
        a.append(_ms_cells(regions, one['segs'], one['amat'], one['rates'], one['y'],
                           cells, flux))
        b.append(_ms_cells(regions, two['segs'], two['amat'], two['rates'], two['y'],
                           cells, flux))
    if xs is not None and len(xs):
        a.append(_ms_points(one['segs'], one['amat'], one['y'], xs)[:, flux])
        b.append(_ms_points(two['segs'], two['amat'], two['y'], xs)[:, flux])
    out.update(probe=st, err=_NULL_EST_FACTOR*_shape_discrepancy(np.vstack(a),
                                                                 np.vstack(b)))
    return out


def _ms_positive(st: np.ndarray, err: float, G: int, bc: tuple[str, str]) -> bool:
    """Positivity of multiple-shooting probe states st (401, 2G+C) beyond
    their estimated error err (see the comment above STEADY_PATHS): the
    states divided by their entry of largest |flux| over all groups (which
    orients and scales them), then in EVERY group g the interior probe flux
    (_interior) above err*max|phi_g| and, on a zero_flux face, J_g(0) >
    err*max|J_g| (left) and -J_g(L) > err*max|J_g| (right), the maxima over
    the probes. False when that entry vanishes or is not finite."""
    phi = st[:, [2*g for g in range(G)]]
    piv = phi[np.unravel_index(int(np.argmax(np.abs(phi))), phi.shape)]
    if not (np.isfinite(piv) and piv != 0):
        return False
    s = np.real(st/piv)
    inner = _interior(bc)
    for g in range(G):
        ph, cur = s[:, 2*g], s[:, 2*g+1]
        if not ph[inner].min() > err*np.abs(ph).max():
            return False
        margin_j = err*np.abs(cur).max()
        if bc[0] == 'zero_flux' and not cur[0] > margin_j:
            return False
        if bc[1] == 'zero_flux' and not -cur[-1] > margin_j:
            return False
    return True


def _ms_scan(regions, precursors, betas, chis, G: int, loop_time_s,
             return_fraction: float, length: float, bc: tuple[str, str]) -> float:
    """Common sigma_a factor of the multigroup fundamental on the
    multiple-shooting steady path (critical_sigma_a with
    steady='multiple_shooting'; the walk, determinacy, positivity and
    selection rules of the comment above STEADY_PATHS). ValueError for a
    sign that cannot be computed, an undetermined root met before a positive
    one, or no positive root on the grid."""
    grid = np.linspace(0.25, 4.0, 1501)
    skipped: list = []                  # determined roots that are not positive

    def sign(f: float) -> float:
        s = _ms_det_sign(regions, precursors, betas, chis, G, loop_time_s,
                         return_fraction, f, **_bckw(bc))
        if not np.isfinite(s):
            raise ValueError(
                "critical_sigma_a (steady='multiple_shooting'): the sign of the "
                'det of the multiple-shooting steady system is not computable at '
                f'the common sigma_a factor {f:.12g} (a layout over {_MS_MAX_SEGS} '
                f'segments of at most {_MS_GROWTH:g} e-folds, or a non-finite '
                'pivot): refused')
        return s

    def found() -> str:
        if not skipped:
            return ''
        return (f'; {len(skipped)} root(s) at common sigma_a factors '
                f'{max(skipped):.10g} .. {min(skipped):.10g} have a determined '
                'steady state that is not positive in every group beyond its '
                'estimated error (higher spatial or energy modes, or a flux '
                'within its estimated error of zero)')

    def judge(lo: float, hi: float) -> float | None:
        f = lo if lo == hi else 0.5*(lo+hi)
        pair = _ms_steady_pair(regions, precursors, betas, chis, G, loop_time_s,
                               return_fraction, f, f, length, bc)
        if not pair['err'] <= _NULL_TOL:
            raise ValueError(
                "no positive-fundamental criticality root (steady='multiple_"
                f"shooting'): the root at the common sigma_a factor {f:.12g} has a "
                'numerically undetermined multiple-shooting steady state, '
                f'estimated flux-shape error {_estimate_text(pair["err"])} (each '
                'group relative to its own maximum, worst group; '
                f'{_NULL_EST_FACTOR:g} x the difference of the solves with the '
                'segment layout and with every segment halved, at the 401 probe '
                f'points) above {_NULL_TOL:.0e}; it can be the fundamental, so no '
                f'root below it is returned (L = {length:g} cm)'+found())
        if _ms_positive(pair['probe'], pair['err'], G, bc):
            return f
        skipped.append(f)
        return None

    s_hi = sign(float(grid[-1]))
    if s_hi == 0.:
        f = judge(float(grid[-1]), float(grid[-1]))
        if f is not None:
            return f
    for i in range(len(grid)-2, -1, -1):
        lo, hi = float(grid[i]), float(grid[i+1])
        s_lo = sign(lo)
        br = None
        if s_lo == 0.:                  # a root on the grid factor itself
            br = (lo, lo)
        elif s_hi != 0. and s_lo != s_hi:
            br = _ms_root(regions, precursors, betas, chis, G, loop_time_s,
                          return_fraction, 1., lo, hi, start=None, **_bckw(bc))
            if br is None or not np.isfinite(br[0]):
                raise ValueError(
                    "critical_sigma_a (steady='multiple_shooting'): the bisection "
                    'of the multiple-shooting det sign change in the common '
                    f'sigma_a factors [{lo:.12g}, {hi:.12g}] failed (a sign that '
                    'is not computable): refused')
        if br is not None:
            f = judge(*br)
            if f is not None:
                return f
        s_hi = s_lo
    raise ValueError("no positive-fundamental criticality root in [0.25, 4.0] "
                     "(steady='multiple_shooting', the multiple-shooting det)"
                     + (found() if skipped else '; no sign change of the det'))


def _ms_undetermined_message(err: float, length: float,
                             offset: float | None = None) -> str:
    """Refusal of an undetermined state on the references' multiple-shooting
    steady path."""
    return ("the multiple-shooting steady state is numerically undetermined "
            "(steady='multiple_shooting'): its estimated flux-shape error "
            f'{_estimate_text(err)} (each group relative to its own maximum, '
            f'worst group; {_NULL_EST_FACTOR:g} x the difference of the solves '
            'with the segment layout and with every segment halved, at the '
            'probe points, the sampled cells and any requested points) exceeds '
            f'{_NULL_TOL:.0e}: the state is not confirmed to that tolerance for '
            f'this material at L = {length:g} cm'
            + ('' if not offset else
               '; the halved-segment solve is at the multiple-shooting root, '
               f'{abs(offset):.1e} (relative) from the sigma_a of the state'))


def _ms_not_positive_message(supplied: bool) -> str:
    """Refusal of a determined multiple-shooting steady state that is not
    positive beyond its estimated error (the references' rule)."""
    rule = ('positive beyond its estimated error (in every group the interior '
            "flux above the estimate times the group's own maximum, and the "
            'outward slope on a zero_flux face)')
    if supplied:
        return ('the multiple-shooting steady state at the supplied sigma_a is '
                f'not {rule}: a higher spatial or energy mode may be critical '
                "there; omit sigma_a to let critical_sigma_a(..., steady='multiple_"
                "shooting') scan for the fundamental")
    return ("the multiple-shooting steady state at the critical_sigma_a(..., "
            f"steady='multiple_shooting') root is not {rule} under the "
            "reference's estimate (over the probe points, the sampled cells and "
            'any requested points; the scan judged its probe points with its own '
            'estimate)')


def _ms_require_critical(regions, precursors, betas, chis, G: int, loop_time_s,
                         return_fraction: float, scale, supplied: bool,
                         length: float, bc: tuple[str, str]) -> None:
    """The criticality test of the multiple-shooting steady path: the
    multiple-shooting det (_ms_det_sign) must change sign or vanish between
    the common factors 1 - _CRIT_RTOL and 1 + _CRIT_RTOL applied to scale
    (_require_critical's rule on that det); a sign that is not computable
    raises the undetermined refusal (estimate inf)."""
    signs = [_ms_det_sign(regions, precursors, betas, chis, G, loop_time_s,
                          return_fraction, scale*f, **_bckw(bc))
             for f in (1.-_CRIT_RTOL, 1.+_CRIT_RTOL)]
    if not all(np.isfinite(s) for s in signs):
        raise ValueError(_ms_undetermined_message(float('inf'), length))
    if _brackets(signs[0], signs[1]):
        return
    if supplied:
        raise ValueError(
            'sigma_a is not critical: det of the multiple-shooting steady system '
            f'has no sign change for sigma_a*(1 +- {_CRIT_RTOL:.0e}) '
            "(steady='multiple_shooting'); omit sigma_a or pass a "
            "critical_sigma_a(..., steady='multiple_shooting') result")
    raise ValueError(
        "the critical_sigma_a(..., steady='multiple_shooting') root fails the "
        'criticality check: det of the multiple-shooting steady system has no '
        f'sign change for sigma_a*(1 +- {_CRIT_RTOL:.0e}) about it')


def _ms_critical_steady(medium: dict, precursors: list[dict], length: float,
                        loop_time_s, return_fraction: float, regions, sigma_a,
                        root_bracket, bc: tuple[str, str], name: str,
                        cells=None, xs=None) -> dict:
    """The steady checks of the references on the multiple-shooting steady
    path (see the comment above STEADY_PATHS), in the default path's order:
    one group refused, fission present, absorbing groups, root_bracket only
    with sigma_a, the reach guard (_ms_reach_guard, named after the calling
    reference; a supplied sigma_a too, before any det) and then the
    precursor reach guard (_ms_precursor_reach_guard, named after the
    calling reference; a supplied sigma_a too, before any det, LU or
    solve), then the critical_sigma_a(..., steady='multiple_shooting') scan
    or a supplied sigma_a, the multiple-shooting criticality test, the
    resolved root (_resolved_root), the state and its estimate
    (_ms_steady_pair, refine 2 at the check root; cells and xs as there),
    determinacy, then positivity; ValueError on each. Returns dict(reg, G,
    C, betas, chis, scale, check_scale, offset, sigma_vec, bracket, err, ms)
    (ms: the refine-1 _ms_steady_nodes dict at scale)."""
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    _ms_multigroup_only(G, name)
    betas, chis = _precursor_arrays(precursors, G)
    reg = _region_tables(regions, length, G, medium)
    _require_fission(reg)
    absorbs = _absorbing_groups(p, reg)
    supplied = sigma_a is not None
    if root_bracket is not None and not supplied:
        raise ValueError('root_bracket goes with a supplied sigma_a (the '
                         'critical_sigma_a root it brackets); the default path '
                         'resolves its own root')
    _ms_reach_guard(name, p['u'], precursors, length, loop_time_s,
                    return_fraction)
    _ms_precursor_reach_guard(name, p['u'], precursors, length, loop_time_s,
                              return_fraction, betas, reg)
    if sigma_a is None:
        crit = critical_sigma_a(medium, precursors, length, loop_time_s,
                                return_fraction, regions,
                                steady='multiple_shooting', **_lrkw(bc))
        sigma_vec = np.atleast_1d(np.asarray(crit[1], dtype=float))
    else:
        sigma_vec = np.atleast_1d(np.asarray(sigma_a, dtype=float))
        if sigma_vec.shape != (G,) or np.any(sigma_vec < 0) \
                or not np.all(np.isfinite(sigma_vec)):
            raise ValueError('sigma_a must be one nonnegative finite value per '
                             'group')
    scale = _sigma_scale(sigma_vec, p, absorbs)
    _ms_require_critical(reg, precursors, betas, chis, G, loop_time_s,
                         return_fraction, scale, supplied, length, bc)
    bracket = _resolved_root(reg, precursors, betas, chis, G, loop_time_s,
                             return_fraction, scale, supplied, root_bracket,
                             length, **_bckw(bc))
    check_scale = scale if bracket is None else scale*_check_factor(bracket)
    offset = _root_offset(bracket)
    pair = _ms_steady_pair(reg, precursors, betas, chis, G, loop_time_s,
                           return_fraction, scale, check_scale, length, bc,
                           cells=cells, xs=xs)
    if not pair['err'] <= _NULL_TOL:
        raise ValueError(_ms_undetermined_message(pair['err'], length, offset))
    if not _ms_positive(pair['probe'], pair['err'], G, bc):
        raise ValueError(_ms_not_positive_message(supplied))
    return dict(reg=reg, G=G, C=C, betas=betas, chis=chis, scale=scale,
                check_scale=check_scale, offset=offset, sigma_vec=sigma_vec,
                bracket=bracket, err=float(pair['err']), ms=pair['ms'])


def _ms_static_reference(medium: dict, precursors: list[dict], length: float,
                         loop_time_s, return_fraction: float, mesh: Mesh1D,
                         sigma_a, regions, root_bracket, bc: tuple[str, str],
                         x) -> dict:
    """static_reference_cell_averages with steady='multiple_shooting' (see
    there and the comment above STEADY_PATHS)."""
    xs = None
    if x is not None:
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        if xs.ndim != 1 or not np.all(np.isfinite(xs)) or np.any(xs < 0.) \
                or np.any(xs > length):
            raise ValueError(f'x must be finite points in [0, {length:g}]')
    left = mesh.cell_centers-mesh.cell_widths/2
    cells = [(left[i], mesh.cell_widths[i]) for i in range(mesh.n_cells)]
    st = _ms_critical_steady(medium, precursors, length, loop_time_s,
                             return_fraction, regions, sigma_a, root_bracket, bc,
                             'static_reference_cell_averages',
                             cells=[cells[i] for i in _sampled_cells(mesh)], xs=xs)
    G, C, reg, ms = st['G'], st['C'], st['reg'], st['ms']
    comps = [2*g for g in range(G)]+[2*G+i for i in range(C)]
    av = _ms_cells(reg, ms['segs'], ms['amat'], ms['rates'], ms['y'], cells, comps)
    phi = [av[:, g] for g in range(G)]
    # unit fission production, from the exact cell averages and the local
    # (region) nu_sigma_f, as on the default path
    nsf = _nu_sigma_f_per_cell(reg, mesh, G)
    norm = _production_integral(phi, nsf, mesh.cell_widths)
    if not np.isfinite(norm) or abs(norm) == 0:
        raise ValueError('degenerate steady state; cannot normalize')
    k = 1.0/norm
    bracket = st['bracket']
    out = dict(sigma_a=st['sigma_vec'], phi0=[f*k for f in phi],
               C0=[av[:, G+i]*k for i in range(C)], coefficient=ms['y'][0]*k,
               root_bracket=(None if bracket is None
                             else (float(bracket[0]), float(bracket[1]))),
               error_estimate=st['err'], phi_x=None, J_x=None, C_x=None)
    if xs is not None:
        pts = _ms_points(ms['segs'], ms['amat'], ms['y'], xs)*k
        out.update(phi_x=pts[:, [2*g for g in range(G)]].T,
                   J_x=pts[:, [2*g+1 for g in range(G)]].T, C_x=pts[:, 2*G:].T)
    return out


def critical_sigma_a(medium: dict, precursors: list[dict], length: float,
                     loop_time_s: float | None, return_fraction: float,
                     regions=None, tol: float = 1e-13, left: str = 'reflecting',
                     right: str = 'reflecting', *,
                     steady: str = 'single_shooting') -> float | tuple[float, np.ndarray]:
    """Sigma_a for which the flowing steady system has a positive fundamental
    state, from det(M) = 0 of the matrix-exponential boundary operator.

    steady: 'single_shooting' (default; everything below) or
    'multiple_shooting' (multigroup only, opt-in; see the comment above
    STEADY_PATHS): the multigroup grid below is walked down from its top on
    the sign of the multiple-shooting det, each sign change bisected to
    _MS_ROOT_RTOL = 1e-13 (tol is not used), each root judged on its
    multiple-shooting state at the 401 probe points against the estimate
    err (1.25 x the per-group difference from the solve with every segment
    halved; undetermined above _NULL_TOL), positive only when every group's
    interior flux exceeds err times its own maximum (and, on a zero_flux
    face, the outward slope err times the group's largest |J|); the first
    determined positive root is returned, an undetermined root met before it
    raises ValueError, as do a sign that cannot be computed and a walk with
    no positive root. One group raises ValueError under this keyword (the
    1-group scan is the default path's). Beyond the path's reach the scan
    does not run: ValueError, before any det, when q = eps/min_i loss_i >
    _MS_REACH_Q = 1e-9, loss_i = 1 - r exp(-lambda_i (loop_time_s + L/u))
    the fraction of family i (every family, beta = 0 included) lost per
    circuit (1 for an open inlet or r = 0), u the root medium's salt speed,
    L = length, eps the double epsilon (the precursor balance then sits in
    the system's last digits and neither the root nor the state is
    resolved; see the comment above STEADY_PATHS). With a loop,
    loop_transfer's checks of loop_time_s and return_fraction come first
    (a non-positive lambda is refused before that, at entry: see the end
    of this docstring).

    det(M) has one root per steady mode. The physical fundamental is the
    LARGEST root and the only one whose flux is positive (see the comment
    above _scan_1g). For 1-group the scan first runs over the root medium's
    sigma_a in [0.4, 1]*nu_sigma_f, 201 points downward from nu_sigma_f. In
    a uniform medium the fundamental lies in [1 - beta_T, 1]*nu_sigma_f
    (beta_T the total delayed fraction), exactly at nu_sigma_f, the grid
    endpoint, when no delayed production is lost: there is none (no
    families, or only zero-beta ones), or loop_time_s = 0 with
    return_fraction = 1 returns every precursor to the inlet undecayed. The
    fundamental is then the flat mode (no leakage), det(M) vanishes at the
    endpoint, and the scan brackets that root within
    nu_sigma_f*(1 -+ _CRIT_RTOL) whenever det changes sign across that
    window (see _grid_bracket_1g) instead of returning the next spatial
    mode, nu_sigma_f - D*(pi/L)**2, or a higher one once that mode shares
    the top grid cell; the bisected root is within tol (relative) of
    nu_sigma_f. The grid's root is returned, unchanged, when its probe
    states pass the determinacy test of the multi-group scan below and its
    flux exceeds the state's own estimated error times its maximum at
    every probe point (certified positive: the fundamental). Otherwise (a
    0.3 % grid cell holding the fundamental together with mode 1 shows no
    sign change, so the grid finds a higher mode; a region set more
    reactive than its root medium has its fundamental above nu_sigma_f; a
    non-fissile root medium has no grid; a flux positive only within its
    error, which a decoupled, less reactive part's local fundamental can
    be) the common scale is searched between the bounds of the
    fundamental, (1 - beta_T)*min and max of nu_sigma_f/sigma_a over the
    regions that absorb, in finer cells above any higher mode found
    (_scan_1g), and the first certified positive root is returned; when
    none is, the largest root found, provided its smallest flux lies within
    the state's estimated error of zero (a flux tail at roundoff level, as
    a weakly fissile region far from the fuel or a region beyond a thick
    absorber can carry), a multiple-shooting re-solve of its state
    resolves no negative lobe either, and no higher mode and no
    numerically undetermined root was found above it (an undetermined root
    above can be the fundamental). The scan finds a root only as a det
    sign change, so two roots closer than its final cell (about _CRIT_RTOL
    relative), such as the pair of two equally reactive parts of the slab
    decoupled by absorbers, are found only when a cell edge of the final
    pass falls between them (otherwise they show no sign change at any
    refinement; 37 of 101, 31 of 117 and 4 of 19 such
    pairs found on three test sets); below an unfound pair a
    lower mode localized in a less reactive part then has negative lobes
    in those parts, far below the single-shooting state's accuracy, and
    the re-solve classes it a higher mode when it resolves those lobes.
    It cannot always: lobes below what the
    double-precision multiple-shooting system resolves (with precursors
    about 1e-12 of the maximum) leave such a mode unresolved. So the
    largest root found, when its flux sign is unresolved (never a
    certified root), is returned only after an
    independent check of the dominant eigenvalue: the Perron root f_R of a
    vertex-centred finite-volume discretization of the same steady
    problem (_fv_perron_scale_1g; a Z-matrix pencil whose LU pivots are
    all positive exactly above that root, Richardson-extrapolated over
    halved meshes) must lie within _DOM_TOL = 1e-4 of the upper bound top
    of the returned scale f_r. Otherwise it raises ValueError, naming the
    estimate: f_R - f_r > _DOM_TOL*top, "a root lies above: the
    fundamental is not separated" (the root found is a lower mode);
    f_r - f_R > _DOM_TOL*top, "the largest root found lies above the
    discrete fundamental: not confirmed"; or "the independent check could
    not be resolved: not confirmed" (mesh difference above _DOM_RES after
    _DOM_HALVINGS halvings, more than _DOM_MAX_UNKNOWNS unknowns, no
    discrete root, or a pencil that is not a Z-matrix, from a negative
    precursor beta or decay constant, which the entry check now refuses
    first). The check never changes a returned
    value: on agreement the walk's root is returned bit for bit. Earlier,
    such a lower mode was returned silently
    (for example, with precursors and an open inlet, a less reactive
    part at the outlet face beyond an absorber of kappa*d 28, below a pair
    1.7e-6 apart; mode 2 was returned, its lobes -2.85e-14 of the maximum,
    and the default references refused its state as not positive); it now
    raises "a root lies above". Residual limits: a lower mode within
    _DOM_TOL*top below the fundamental would still be accepted, and an
    unresolved fundamental whose scan root lies more than _DOM_TOL*top
    off would be refused (see the comment above _DOM_TOL for the measured
    margins). When no root qualifies, the scan raises ValueError and
    says what it found (numerically undetermined roots, higher modes whose
    fundamental is not separated from the next root, unresolved roots below
    either); a fissile region without absorption leaves the bound undefined
    and raises when that search is needed.
    For multi-group all sigma_a are scaled by a
    common factor and the FUNDAMENTAL root is the largest one whose WHOLE
    flux profile is positive in every group (higher modes leak more and turn
    critical at smaller scales; a first-component sign check alone selects
    higher modes, and a fast-only check accepts an energy mode with a
    negative thermal flux). The precursors are nonnegative whenever the flux
    is positive (beta >= 0, nonnegative inlet/return condition), so they are
    not tested separately.
    On long multi-group slabs the single-shooting null state, though it can
    still look positive, is not resolved. A multi-group root whose probe
    states differ from an independent multiple-shooting solve by an
    estimated flux-shape error above _NULL_TOL = 1e-3 in any group (each
    group relative to its own maximum; see the _NULL_TOL comment) is
    therefore never returned: it can be neither confirmed nor
    excluded as the fundamental. Skipping it cannot select a wrong root
    whose negative flux lobes are resolved, because the fundamental is the
    only positive steady state and a lower (higher-mode) root has negative
    flux lobes; the multi-group test judges the computed sign, so a lobe
    below the state's accuracy (the local fundamental of a decoupled, less
    reactive part can carry one; the 1-group scan requires the flux to
    exceed its estimated error) is not detected. With no determined
    positive root the scan raises ValueError, naming the undetermined
    roots. The many det sign changes of long looped slabs that are
    roundoff (the multiple-shooting system is not singular there) have a
    garbage single-shooting state and are refused the same way. Measured on the
    shipped 2-G material (the 0.3.0 medium; open inlet, 8 s loop
    r = 0.9, 20 s loops r = 1 and 0.9): found to L = 168 cm for every
    inlet, at 169 and 171 cm when that root's own probe states are resolved
    in every group (6 of the 8 inlet/length pairs), refused from 173 cm
    (without the test it would return 198 cm roots whose states are wrong
    by 3e-2 to 4e-2, or that lie 2e-4 to 4e-4 off the fundamental, and
    216 cm roots 5e-3 off it).
    The 1-group scan applies the same determinacy test to its roots (a root
    it returns has passed it and is certified positive, or is the largest
    root found with a flux of unresolved sign, confirmed by the
    finite-volume dominance check, see above), and the
    references apply it again to the state they return (on the default
    path against the multiple-shooting solve at that system's own root, so
    the scan root's offset from the exact root counts; see the comment
    above _MS_ROOT_RTOL).
    Zero-fission (reflector) and zero-absorption regions are allowed: the
    scale multiplies every region's sigma_a, is read off the root medium's
    sigma_a and therefore needs sigma_a > 0 in the root medium in every
    group that absorbs anywhere (pass the fuel as the root medium); a group
    that absorbs nowhere stays at zero. nu_sigma_f == 0 in every region and
    group has no fundamental and raises ValueError. A 1-group root medium
    must absorb but need not be fissile: without fission it has no grid,
    and _scan_1g searches the common scale directly.
    Returns a float for 1-group and
    (scale, per-group sigma_a array) for multi-group. With regions, all
    regions' sigma_a are multiplied by the same factor and the returned
    value(s) refer to the root medium; every region must share the root
    medium's salt speed u (see _region_tables). The root itself involves
    no finite-difference spatial discretization; only the dominance check
    of a 1-group unresolved return does (it never changes the root).
    left / right: the faces, 'reflecting' (J_g = 0, default) or 'zero_flux'
    (phi_g = 0, the extrapolated boundary of a bare slab). On a zero_flux
    face the flux is zero, so the positivity tests judge the probes inside
    the slab and the face's outward slope (J_g(0) > 0, J_g(L) < 0 in every
    group; 1-group: beyond the state's estimated error times the largest
    |J|), and the 1-group walk searches down to sigma_a = 0 (the leakage
    has no lower bound of its own; see _scan_1g). The multi-group grid is
    unchanged ([0.25, 4] times sigma_a).
    precursors are checked at entry, on both steady paths, by
    operators.check_precursors (finite nonnegative beta, positive lambda,
    sum_i beta_ig < 1 in every group): ValueError with its message
    (otherwise, e.g. lambda < 0 at an open inlet could
    return a certified root).
    """
    bc = _expm_bc(left, right)
    check_precursors(precursors)
    multiple = _steady_arg(steady) == 'multiple_shooting'
    p = _group_arrays(medium)
    G = p['G']
    if multiple:
        _ms_multigroup_only(G, 'critical_sigma_a')
    betas, chis = _precursor_arrays(precursors, G)
    reg = _region_tables(regions, length, G, medium)
    _require_fission(reg)
    _absorbing_groups(p, reg)
    if multiple:
        _ms_reach_guard('critical_sigma_a', p['u'], precursors, length,
                        loop_time_s, return_fraction)
        f = _ms_scan(reg, precursors, betas, chis, G, loop_time_s,
                     return_fraction, length, bc)
        return (float(f), p['sigma_a']*f)

    def system(scale):
        return _steady_system(reg, precursors, betas, chis, G, loop_time_s,
                              return_fraction, scale, **_bckw(bc))

    def det_at(scale) -> float:
        m, _ = system(scale)
        return float(np.linalg.det(m).real)

    probe_x = _probe_x(length)
    step = max(1, int(_MS_SEG//(probe_x[1]-probe_x[0])))
    quick = np.arange(0, probe_x.size, 100)            # x = 0, L/4, L/2, 3L/4, L
    full = np.unique(np.concatenate([np.arange(0, probe_x.size, step), quick]))

    def null_state(scale) -> tuple[np.ndarray, np.ndarray]:
        """(y(0), full initial state z0) of the steady null state at scale."""
        m, _ = system(scale)
        coef = _steady_null_coefficients(m)
        return coef, np.concatenate([coef, _affinite_state([])])

    def staged_determined(scale, z0: np.ndarray) -> bool:
        """The null state's probe states (the _state_at values the
        positivity test judges) are checked against the multiple-shooting
        solve, first at x = 0, L/4, L/2, 3L/4, L (which rejects the many
        roundoff det roots of long looped slabs cheaply: their
        single-shooting state is garbage), then at probe points at most
        _MS_SEG cm apart: False when an estimated error exceeds _NULL_TOL."""
        for idx in (quick, full):
            st = np.array([np.real(_state_at(reg, probe_x[i], z0, precursors,
                                             0., betas, chis, None, [], scale))
                           for i in idx])
            err = _null_state_error(reg, precursors, betas, chis, G,
                                    loop_time_s, return_fraction, scale,
                                    probe_x[idx], st, **_bckw(bc))
            if not err <= _NULL_TOL:
                return False
        return True

    def positive_profile(scale) -> tuple[bool, bool]:
        """(determined, positive) for the multi-group null state at scale:
        staged_determined, and then _fundamental_sign's whole-profile test
        (every group's computed flux > 0 on the 401 probe points);
        positivity is not judged on an undetermined null state."""
        coef, z0 = null_state(scale)
        if not staged_determined(scale, z0):
            return False, False
        return True, _fundamental_sign(reg, coef, precursors, betas, chis,
                                       length, G, scale=scale, **_bckw(bc))[1]

    def sign_class(scale) -> str:
        """1-group class of the null state at scale (see _scan_1g):
        'undetermined' unless it passes staged_determined and its estimated
        error err at all 401 probe points (_null_state_error) is at most
        _NULL_TOL; else, with the state oriented by its largest |flux| and
        a = err*max|flux|, 'positive' when every probe flux exceeds a (its
        sign is certified: the fundamental), 'negative' when a flux value
        lies below -a (a negative lobe: a higher mode). Otherwise the
        smallest flux lies within the state's error of zero, so its sign,
        and the orientation rule of _fundamental_sign that a negative value
        flips, are decided by roundoff. Such a state can be the fundamental
        with a flux tail below its accuracy, or a higher mode whose negative
        lobe is (e.g. the local fundamental of a decoupled, less reactive
        part of the slab, negative away from that part only below the
        state's accuracy). Its sign is then
        judged again on the multiple-shooting state, whose roundoff does not
        grow like exp(rate*L) (_ms_negative_lobe): 'negative' when that
        resolves a negative lobe, else 'unresolved'. On a zero_flux face
        the probe 1e-12 cm from it is not judged (_interior) and the face's
        outward slope (_face_slopes) is judged against err times the
        largest |J| on the probes instead."""
        _, z0 = null_state(scale)
        if not staged_determined(scale, z0):
            return 'undetermined'
        st = _probe_states(reg, z0, precursors, 0., betas, chis, None, [],
                           length, scale=scale)
        err = _null_state_error(reg, precursors, betas, chis, G, loop_time_s,
                                return_fraction, scale, probe_x, st, **_bckw(bc))
        if not err <= _NULL_TOL:
            return 'undetermined'
        phi = st[:, 0]
        orient = np.sign(phi[int(np.argmax(np.abs(phi)))])
        phi = phi*orient
        margin = err*np.abs(phi).max()
        inner = phi[_interior(bc)]
        slopes = _face_slopes(orient*st, bc, G)
        margin_j = err*np.abs(st[:, 1]).max() if slopes.size else 0.
        if inner.min() > margin and bool(np.all(slopes > margin_j)):
            return 'positive'
        if inner.min() < -margin or bool(np.any(slopes < -margin_j)) \
                or _ms_negative_lobe(reg, precursors, betas, chis, G, loop_time_s,
                                     return_fraction, scale, **_bckw(bc)):
            return 'negative'
        return 'unresolved'

    if G == 1:
        sa0 = float(p['sigma_a'][0])        # > 0: _absorbing_groups
        nu_sf = float(p['nu_sigma_f'][0])
        refused: list = []
        judged: dict = {}                   # {scale: class} of every root judged

        def judge(scale) -> str:
            """sign_class, recording the class it gives."""
            cls = sign_class(scale)
            judged[scale] = cls
            return cls

        if nu_sf > 0:
            # The original grid scan over the root medium's sigma_a; its root
            # is returned unchanged when its probe states are determined and
            # positive (then it is the fundamental; see _scan_1g).
            bracket = _grid_bracket_1g(det_at, nu_sf, sa0)
            if bracket is not None:
                lo, hi = bracket
                f, _, hi = _bisect_det(det_at, lo, hi, det_at(lo),
                                       tol*nu_sf/sa0)
                cls = judge(f)
                if cls == 'positive':
                    return float(f*sa0)
                refused.append((f, cls, hi))
        f = _scan_1g(det_at, judge, reg, float(betas[:, 0].sum()), tol, sa0,
                     length, refused, **({'leaky': True} if 'zero_flux' in bc
                                         else {}))
        walk = {'final_cell': getattr(f, 'final_cell', None)}
        if judged.get(f) != 'positive':
            # The largest root found, with a flux sign not resolved (the
            # walk's or the refused grid root; a root without a recorded
            # class is treated alike): returned only when the independent
            # finite-volume Perron root agrees (see the comment above
            # _DOM_TOL), else ValueError. The returned double is the walk's.
            try:
                res = _fv_perron_scale_1g(medium, precursors, length, loop_time_s,
                                          return_fraction, regions=regions,
                                          left=left, right=right)
            except ValueError as exc:
                raise ValueError(_dominance_refusal(
                    f, sa0, None, str(exc), final_cell=walk.get('final_cell'))) from exc
            refusal = _dominance_refusal(f, sa0, res, final_cell=walk.get('final_cell'))
            if refusal is not None:
                raise ValueError(refusal)
        return float(f*sa0)
    grid = np.linspace(0.25, 4.0, 1501)
    dets = np.array([det_at(f) for f in grid])
    roots = []
    undetermined = []

    def judge(lo: float, hi: float) -> None:
        """Bisect the bracket [lo, hi] and file its root as positive
        (determined, positive flux), undetermined or neither."""
        flo = det_at(lo)
        for _ in range(100):
            if hi-lo < tol:
                break
            mid = 0.5*(lo+hi)
            fmid = det_at(mid)
            if _brackets(flo, fmid):
                hi = mid
            else:
                lo, flo = mid, fmid
        f = 0.5*(lo+hi)
        determined, positive = positive_profile(f)
        if not determined:
            undetermined.append(f)
        elif positive:
            roots.append(f)

    # A sign change across a grid cell brackets a root; so does an exact
    # zero of det on a grid point (bisecting [grid[i], grid[i+1]] from
    # det(grid[i]) = 0 converges to grid[i], as the 1-group endpoint bracket
    # does). The product test alone missed such a root (e.g. a flat 2-G
    # fundamental without precursors at a scale on the grid).
    for i in range(len(grid)-1):
        if dets[i] == 0. or _opposite(dets[i], dets[i+1]):
            judge(grid[i], grid[i+1])
    if dets[-1] == 0.:
        judge(grid[-1], grid[-1])
    if not roots:
        msg = 'no positive-fundamental criticality root in [0.25, 4.0]'
        if undetermined:
            msg += (f'; {len(undetermined)} root(s) between '
                    f'{min(undetermined):.6g} and {max(undetermined):.6g} have a '
                    'numerically undetermined steady null state (estimated '
                    'flux-shape error, worst group relative to its own '
                    f'maximum, above {_NULL_TOL:.0e} against a '
                    f'multiple-shooting solve): L = {length:g} cm '
                    'is beyond the numerically resolvable slab length for '
                    'this material')
        raise ValueError(msg)
    f = max(roots)
    return (float(f), p['sigma_a']*f)


def static_reference_cell_averages(medium: dict, precursors: list[dict], length: float,
                                   loop_time_s: float | None, return_fraction: float,
                                   mesh: Mesh1D, sigma_a=None, regions=None,
                                   root_bracket=None, left: str = 'reflecting',
                                   right: str = 'reflecting', *,
                                   steady: str = 'single_shooting', x=None) -> dict:
    """Exact steady coupled state (critical by default) as cell averages.

    steady: 'single_shooting' (default; everything below) or
    'multiple_shooting' (multigroup only, opt-in; see the comment above
    STEADY_PATHS), for long or stiff multigroup slabs whose single-shooting
    state is refused as undetermined. Under it the default sigma_a comes
    from critical_sigma_a(..., steady='multiple_shooting'); the criticality
    test is the multiple-shooting det's sign change across sigma_a*(1 -+
    1e-5); root_bracket (argument and returned) as below; the returned state
    is the multiple-shooting state at sigma_a (exact cell averages of every
    cell, normalized to unit fission production as below; coefficient: its
    state at x = 0, which single shooting would propagate with the roundoff
    growth this path avoids); its estimated error, error_estimate (returned),
    is 1.25 x the per-group difference from the solve with every segment
    halved (at the root the check solves at), over the 401 probe points, the
    sampled cells and the points x, and must not exceed _NULL_TOL = 1e-3;
    the state must be positive beyond that estimate in every group (interior
    flux above it times the group's maximum, outward slope on a zero_flux
    face), else ValueError. Beyond the path's reach (q = eps/min_i loss_i >
    _MS_REACH_Q = 1e-9, loss_i = 1 - r exp(-lambda_i (loop_time_s + L/u)),
    every family; see critical_sigma_a and the comment above STEADY_PATHS)
    it raises ValueError before any det, LU or solve, with or without a
    supplied sigma_a or root_bracket, and so does it beyond the precursor
    density's reach (Q_C = q T/(beta_T L) > _MS_REACH_QC = 1e-5; beta_T the
    smallest total delayed fraction of a fissile group; an open inlet,
    return_fraction 0, no family, or no fissile group with B_h > 0 give
    Q_C = 0; see the comment above STEADY_PATHS), named after this
    function, before any det, LU or solve likewise. x (points in [0, L]; this path
    only): point values of the returned state from the multiple-shooting
    nodes, returned as phi_x ((G, nx)), J_x and C_x ((C, nx)); None
    without x. One group raises ValueError under the keyword; on the
    default path x raises ValueError (pass the returned coefficient to
    state_at_points).

    Returns phi0 (per group; a 1-D array for 1-group), C0 (per family), the
    critical sigma_a, and the state coefficient vector. With regions, all
    regions' sigma_a are scaled by a common factor and the returned sigma_a
    refers to the root medium. sigma_a must be critical to a relative
    _CRIT_RTOL = 1e-5: det of the steady boundary system must change sign
    when every group's sigma_a is scaled by 1 -+ 1e-5, else ValueError (a
    non-critical sigma_a has no steady state). This test does not depend on
    the system's conditioning, which degrades like exp(kappa*L) on long
    slabs; it is reliable while the det sign is resolved within 1e-5 of the
    root (measured on the shipped media: to 1e-10 for 1-G to L = 500 cm and
    the 0.3.0 2-G to L = 90 cm, 1e-9 to 1e-7 for 2-G at L = 108-144 cm,
    1e-5 at L = 162 cm) and no second root lies within 1e-5 (the next
    spatial mode is D*(pi/L)**2/sigma_a away in 1-G, ~6e-3 at L = 400 cm).
    An offset of
    about 1e-5 itself is undetermined. The returned state must be
    numerically resolved: its cell averages are compared with an independent
    multiple-shooting solve of the same steady system (cells about 10 cm
    apart, first and last always), PER GROUP: an estimated flux-shape error
    above _NULL_TOL = 1e-3 in any group, relative to that group's own
    maximum, raises ValueError ("numerically undetermined"; see the
    _NULL_TOL comment; that error on long slabs includes the cell-by-cell
    march's and grows with the cell count). On the default path (sigma_a
    from critical_sigma_a) the multiple-shooting solve is at that system's
    own criticality root (its det, mathematically the single-shooting det
    up to a constant sign, bisected to 1e-13 relative within
    sigma_a*(1 -+ 1e-5); see the comment
    above _MS_ROOT_RTOL), so the estimate includes the scan root's offset
    from the exact root: 1.20-1.37x the true per-group error at the scan
    roots of the validation sets (1.16-1.44x at the double nearest the
    exact root); ValueError when that det has no sign change in the window
    (the scan root is not confirmed). A supplied sigma_a is checked as
    given, at itself (its offset from the exact root is the caller's: the
    check at the same sigma_a cannot see it, 0.89-1.82x at a scan root),
    unless root_bracket is passed with it: a critical_sigma_a root's
    resolved bracket as this function returns it, (lo, hi), common factors
    of sigma_a with 1 - 1e-5 <= lo <= hi <= 1 + 1e-5; the check then solves
    at that root as on the default path (ValueError when the det has no
    sign change across it; a wider bracket is bisected first). The shipped
    2-G material (0.3.0) is resolved to L = 168 cm for every tested inlet
    (40, 120 and 400 cells), decided state by state at 169 and 171 cm and
    refused from 173 cm, on the default path (the same decisions with and
    without the root-aware check) and for a supplied scan root alike. The
    null
    state must be a positive fundamental mode (every group flux > 0 on the
    probe grid, a reflector region included; precursors then are >= 0
    analytically), else ValueError. A supplied sigma_a is finite and
    nonnegative (zero only in a group that absorbs in no region); a medium
    without fission (nu_sigma_f == 0 in every region and group) has no
    fundamental and raises ValueError.

    Normalization: phi0, C0 and coefficient are scaled by one common factor
    so that the fission production integral sum_g int nu_sigma_f,g(x)
    phi0_g(x) dx equals 1 (unit transverse area; nu_sigma_f is each cell's
    local region value). The integral is summed from the cell averages,
    sum_g sum_i nu_sigma_f,g,i phi0_g,i dx_i, which is exact to roundoff:
    the averages are exact and nu_sigma_f is constant per cell. The raw
    null vector has an arbitrary scale; every artifact manifest claims this
    normalization, and harmonic_reference_cell_averages applies the same
    one to the phi0 its forcing is built on.

    root_bracket (returned): the resolved bracket (lo, hi) of the root the
    check solved at, as common factors of the returned sigma_a (default
    path, or the refined root_bracket argument; None for a supplied
    sigma_a without one). Pass it, with sigma_a, to
    harmonic_reference_cell_averages to check a frequency sweep at the
    same root (run_case does).

    left / right: the faces, 'reflecting' (default) or 'zero_flux' (phi_g =
    0; critical_sigma_a's positivity rule on that face: interior probes and
    the outward slope); every check above runs with the same faces.
    precursors: checked at entry (both steady paths, with or without a
    supplied sigma_a) by operators.check_precursors, as in
    critical_sigma_a."""
    bc = _expm_bc(left, right)
    check_precursors(precursors)
    if _steady_arg(steady) == 'multiple_shooting':
        return _ms_static_reference(medium, precursors, length, loop_time_s,
                                    return_fraction, mesh, sigma_a, regions,
                                    root_bracket, bc, x)
    if x is not None:
        raise ValueError("x (point values of the returned state) is an output of "
                         "steady='multiple_shooting'; on the default path pass the "
                         'returned coefficient to state_at_points')
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    reg = _region_tables(regions, length, G, medium)
    _require_fission(reg)
    absorbs = _absorbing_groups(p, reg)
    supplied = sigma_a is not None
    if root_bracket is not None and not supplied:
        raise ValueError('root_bracket goes with a supplied sigma_a (the '
                         'critical_sigma_a root it brackets); the default path '
                         'resolves its own root')
    if sigma_a is None:
        crit = critical_sigma_a(medium, precursors, length, loop_time_s,
                                return_fraction, regions, **_lrkw(bc))
        sigma_a = crit[1] if isinstance(crit, tuple) else crit
    sigma_vec = np.atleast_1d(np.asarray(sigma_a, dtype=float))
    if sigma_vec.shape != (G,):
        raise ValueError('sigma_a must be a scalar (1-group) or one value per group')
    if np.any(sigma_vec < 0) or not np.all(np.isfinite(sigma_vec)):
        raise ValueError('sigma_a must be finite and nonnegative')
    scale = _sigma_scale(sigma_vec, p, absorbs)
    _require_critical(reg, precursors, betas, chis, G, loop_time_s,
                      return_fraction, scale, supplied=supplied, **_bckw(bc))
    # The root the determinacy check solves at (see the comment above
    # _MS_ROOT_RTOL): the multiple-shooting root on the default path and
    # with a root_bracket, sigma_a itself otherwise.
    bracket = _resolved_root(reg, precursors, betas, chis, G, loop_time_s,
                             return_fraction, scale, supplied, root_bracket,
                             length, **_bckw(bc))
    check_scale = scale if bracket is None else scale*_check_factor(bracket)
    m, mv = _steady_system(reg, precursors, betas, chis, G, loop_time_s,
                           return_fraction, scale, **_bckw(bc))
    coef = _steady_null_coefficients(m)
    sign, positive = _fundamental_sign(reg, coef, precursors, betas, chis,
                                       length, G, scale=scale, **_bckw(bc))
    if sign < 0:
        coef = -coef
    z0 = np.concatenate([coef, _affinite_state([])])
    cell_left = mesh.cell_centers-mesh.cell_widths/2
    cell_right = cell_left+mesh.cell_widths
    per_cell = _cell_matrices(reg, cell_left, cell_right, precursors, 0., betas, chis,
                              None, [], scale=scale)
    comps = [2*g for g in range(G)]+[2*G+i for i in range(C)]
    av = _cell_averages(per_cell, z0, mesh, comps)
    # Determinacy before positivity: an unresolved state is not judged.
    _require_determined(reg, precursors, betas, chis, G, loop_time_s,
                        return_fraction, check_scale, mesh, av[:G], length,
                        _root_offset(bracket), **_bckw(bc))
    if not positive:
        raise ValueError(_not_positive_message(supplied))
    phi, C_ = av[:G], av[G:]
    # Normalize: integrated fission-source-weighted flux equals one (unit
    # transverse area). The raw SVD null vector carries an arbitrary scale;
    # every artifact manifest claims this normalization, so enforce it.
    # Weight with the local (region) nu_sigma_f, not the outer medium's.
    nsf = _nu_sigma_f_per_cell(reg, mesh, G)
    norm = _production_integral(phi, nsf, mesh.cell_widths)
    if not np.isfinite(norm) or abs(norm) == 0:
        raise ValueError('degenerate steady state; cannot normalize')
    k = 1.0/norm
    phi = [np.asarray(f)*k for f in phi]
    C_ = [np.asarray(c)*k for c in C_]
    coef = coef*k
    return dict(sigma_a=(float(sigma_vec[0]) if G == 1 else sigma_vec),
                phi0=(phi[0] if G == 1 else phi), C0=C_, coefficient=coef,
                root_bracket=(None if bracket is None
                              else (float(bracket[0]), float(bracket[1]))))


def _precursor_source_entries(source_c, C: int, n: int) -> list[np.ndarray]:
    """The per-family entries of a precursor volume source source_c, the
    layout rule shared by the FV solves (solve_coupled, solve_coupled_arrays)
    and the expm reference (_precursor_source_layout): a sequence (list,
    tuple or array) of exactly C entries, one per family, each a scalar or
    one value per cell (length n); else ValueError. Returns the entries as
    complex arrays (no finiteness check here)."""
    if isinstance(source_c, np.ndarray) and source_c.ndim >= 1:
        entries = [np.asarray(s, dtype=complex) for s in source_c]
    elif isinstance(source_c, (list, tuple)):
        entries = [np.asarray(s, dtype=complex) for s in source_c]
    else:
        raise ValueError(f'source_c must be a sequence of C = {C} entries (one per '
                         'precursor family), each a scalar or one value per cell')
    if len(entries) != C:
        raise ValueError(f'source_c has {len(entries)} entries for C = {C} precursor '
                         'families (one entry per family)')
    for k, e in enumerate(entries):
        if not (e.ndim == 0 or e.shape == (n,)):
            raise ValueError(f'source_c[{k}] of shape {e.shape}: a scalar or one value '
                             f'per cell (n = {n}) is required')
    return entries


def _precursor_source_layout(source_c, C: int, n: int) -> tuple[np.ndarray | None,
                                                                np.ndarray | None]:
    """The precursor volume source of steady_source_cell_averages, in the
    layout of the FV solves' source_c (one entry per family, each a scalar
    or one value per cell; the conservative-row source, not divided by u).
    Returns (qc_family, qc_cell), exactly one not None: qc_family (C,) is
    uniform over the cells, qc_cell (C, n) per family and cell. ValueError
    for a source that is not a sequence of exactly C entries, an entry that
    is neither a scalar nor a length-n array, or a non-finite value."""
    entries = _precursor_source_entries(source_c, C, n)
    for k, e in enumerate(entries):
        if not np.all(np.isfinite(e)):
            raise ValueError(f'source_c[{k}] must be finite')
    if all(e.ndim == 0 for e in entries):
        return np.array([complex(e) for e in entries], dtype=complex), None
    return None, np.array([np.broadcast_to(e, (n,)) for e in entries], dtype=complex)


def _sine_group(g, G: int) -> int:
    """A group key of source_sin: an integer from 0 to G - 1, not a bool."""
    if (isinstance(g, (bool, np.bool_)) or not isinstance(g, (int, np.integer))
            or not 0 <= g < G):
        raise ValueError(f'source_sin: the group key {g!r} must be an integer from 0 to '
                         f'{G-1} (G = {G})')
    return int(g)


def steady_source_cell_averages(medium: dict, precursors: list[dict], length: float,
                                loop_time_s: float | None, return_fraction: float,
                                mesh: Mesh1D, source_n: float | np.ndarray = 0.0,
                                regions=None, source_sin=None,
                                omega: float = 0.0, left: str = 'reflecting',
                                right: str = 'reflecting', source_c=None,
                                *, source_inlet=None) -> tuple:
    """Exact solution for a neutron volume source (any criticality), steady
    (omega=0, default) or harmonic at omega: cell averages of phi and C_i.
    source_n: a scalar (uniform), one value per group (1-D, length G), one
    per cell (1-D, length n, 1-group only) or a (G, n) array (per group and
    cell): the rule of _source_layout, shared with the FV solves and
    shooting; anything else raises ValueError (a 1-D length G == n_cells
    >= 2 reads both ways; a 1-D length-n source with G >= 2, which this
    reference used to apply to every group, and a flat or transposed
    array: pass (G, n)). Uniform (scalar, per group) sources go through
    the region composite, per-cell ones through the marched transition.
    source_sin: {group: (q0, kappa)} adds q0 sin(kappa x) to that group's
    source; group an integer from 0 to G - 1 (not a bool), else ValueError.
    left / right: 'reflecting' (default) or 'zero_flux' faces.
    source_c: a precursor volume source in the FV
    solves' layout and convention (solve_coupled's source_c: one entry per
    family, a scalar or one value per cell, on the conservative row
    u C_i' + (lambda_i + i omega) C_i = sum_g beta_ig nu_sigma_f,g phi_g +
    source_c_i), carried in the state equation as its ODE form
    C_i' = ... + source_c_i/u (_precursor_source_layout); piecewise constant
    per cell like a per-cell source_n. None (default): no precursor source,
    the computation as before the option existed.
    source_inlet: None (default; not entered) or one
    finite complex value per family, added on the precursor boundary row,
    mv[2G+i] += q_in,i (the exact reference's source_inlet): the inlet
    dC_i(0+) = H_i(omega) dC_i(L-) + q_in,i of the conservative velocity
    form's face terms and of a modulated loop transit."""
    check_precursors(precursors)
    bc = _expm_bc(left, right)
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    reg = _region_tables(regions, length, G, medium)
    si = _source_inlet_arg(source_inlet, C)
    nc = mesh.n_cells
    sines = [] if source_sin is None else [
        (_sine_group(g, G), float(q0), float(kappa)) for g, (q0, kappa) in source_sin.items()]
    q_group, q_cell = _source_layout(source_n, G, nc)
    q_list = None if q_group is None else [q_group]*len(reg)
    qkw: dict = {}
    if source_c is not None:
        qc_family, qc_cell = _precursor_source_layout(source_c, C, nc)
        qkw = ({'qc_list': [qc_family]*len(reg)} if qc_cell is None
               else {'qc_cell': qc_cell})
    n = 2*G+C
    aff0 = _affinite_state(sines)
    cell_left = mesh.cell_centers-mesh.cell_widths/2
    cell_right = cell_left+mesh.cell_widths
    per_cell = _cell_matrices(reg, cell_left, cell_right, precursors, omega, betas,
                              chis, q_list, sines, scale=1.0, q_cell=q_cell, **qkw)
    if q_cell is None and 'qc_cell' not in qkw:
        T = _composite(reg, precursors, omega, betas, chis, q_list, sines,
                       **({} if not qkw else {'qc_list': qkw['qc_list']}))
    else:
        # A per-cell source cannot live in a single-region composite: march
        # the per-cell matrices (source in the affine column) over the mesh
        # to build the full-length transition used by the boundary system.
        T = None
        for M, dx in zip(per_cell, mesh.cell_widths):
            P = la.expm(M*dx)
            T = P if T is None else P@T
    assert T is not None
    aff_vec = np.zeros(T.shape[0], dtype=complex)
    aff_vec[n:n+len(aff0)] = aff0
    m, mv = _boundary_system(T, aff_vec, n, G, precursors, omega, loop_time_s,
                             return_fraction, **_bckw(bc))
    if si is not None:
        mv[2*G:2*G+C] += si
    coef = la.solve(m, mv)
    z0 = np.concatenate([coef, aff0])
    comps = [2*g for g in range(G)]+[2*G+i for i in range(C)]
    av = _cell_averages(per_cell, z0, mesh, comps)
    phi, C_ = av[:G], av[G:]
    return (phi[0] if G == 1 else phi, C_)


def harmonic_reference_cell_averages(medium: dict, precursors: list[dict],
                                     mesh: Mesh1D, omega: float, loop_time_s,
                                     return_fraction: float, delta_sigma_a: float,
                                     regions=None,
                                     sigma_a: float | np.ndarray | None = None,
                                     root_bracket=None, left: str = 'reflecting',
                                     right: str = 'reflecting', *,
                                     steady: str = 'single_shooting'
                                     ) -> np.ndarray | list[np.ndarray]:
    """Independent dynamic reference: exact delta-phi cell averages for the
    absorption forcing b_n = -delta_sigma_a*phi0(x) about the critical steady
    state (which the reference computes itself via the null state).

    The forcing acts on the fast group (group 0) only: b_0 =
    -delta_sigma_a*phi0_0(x) and b_g = 0 for g >= 1, i.e. a perturbation
    of group 0's sigma_a alone (the perturbed-group source run_case builds
    on the FV side). The response is returned for every group. phi0
    carries the static_reference_cell_averages normalization, sum_g int
    nu_sigma_f,g(x) phi0_g(x) dx = 1 (unit transverse area, local region
    nu_sigma_f, summed from the exact cell averages). The response is
    linear in delta_sigma_a and refers to that unit-production state;
    run_case passes delta_sigma_a = 1 (a per-unit transfer function) and
    scales by the case amplitude afterwards. Pass
    sigma_a (a criticality scan result) to skip the internal scan, e.g. to
    keep a frequency sweep consistent with a static reference call. The
    steady state obeys the same criticality (det sign change within a
    relative _CRIT_RTOL = 1e-5), determinacy (the same multiple-shooting
    check of its steady cell averages, estimated error at most _NULL_TOL =
    1e-3 in every group relative to its own maximum) and whole-profile
    positivity checks as
    static_reference_cell_averages, with the same steady envelope; a
    non-critical, numerically undetermined or higher-mode steady state
    raises ValueError. The returned response itself (steady forcing,
    normalization and the dynamic single-shooting solve, whose roundoff
    growth rises with omega) is then checked against an independent
    multiple-shooting solve of the same steady and dynamic system at cells
    about 10 cm apart, first and last always, each group relative to its own
    response maximum: an estimated error above _NULL_TOL = 1e-3 raises
    ValueError ("the harmonic response at omega = ... is numerically
    undetermined"; see the harmonic part of the _NULL_TOL comment). On the
    default path, and with root_bracket (the static reference's returned
    bracket, passed with its sigma_a), both checks solve the
    multiple-shooting problem at that system's own criticality root, as
    static_reference_cell_averages does (see the comment above
    _MS_ROOT_RTOL), so the scan root's offset from the exact root, which
    moves the low-frequency response most, counts in the estimate
    (1.250-1.252x the true per-group error on the validation set, against
    0.095-4.7x for the check at the scan root itself, which accepted
    responses wrong by up to 2.3e-3); a supplied sigma_a without
    root_bracket is checked at itself. The limit follows the medium's
    fastest spatial rate at omega: on the shipped 0.3.0 2-G material (40
    cells), whose rate stays at 0.166 /cm up to 1e3 rad/s, every length to
    150-165 cm is accepted at omega <= 10 rad/s, 160 cm at 100 rad/s and
    150-160 cm at 1e3 rad/s (root-aware; the same ranges at the scan root);
    1-G to 1000 cm up to 316 rad/s and 500-550 cm at 1e3 rad/s. Accepted
    values are unchanged by the check. left / right: 'reflecting' (default)
    or 'zero_flux' faces, for the steady state, its checks and the dynamic
    solve alike (as in static_reference_cell_averages). steady: only
    'single_shooting' (the default); 'multiple_shooting' raises ValueError,
    since the dynamic solve here is single shooting (see the comment above
    STEADY_PATHS): use propagating_reference_cell_averages(..., k=0,
    steady='multiple_shooting') for the same absorption forcing, or
    point_source_response. precursors: checked at entry (with or without
    a supplied sigma_a) by operators.check_precursors, as in
    critical_sigma_a."""
    bc = _expm_bc(left, right)
    check_precursors(precursors)
    if _steady_arg(steady) == 'multiple_shooting':
        raise ValueError(
            "harmonic_reference_cell_averages has no steady='multiple_shooting' "
            'path: its dynamic solve is single shooting; use '
            "propagating_reference_cell_averages(..., forcing={'sigma_a': "
            "[delta_sigma_a, 0, ...]}, k=0, steady='multiple_shooting') for the "
            'same absorption forcing (multiple shooting throughout), or '
            'point_source_response')
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    reg = _region_tables(regions, mesh.length, G, medium)
    _require_fission(reg)
    absorbs = _absorbing_groups(p, reg)
    n = 2*G+C
    supplied = sigma_a is not None
    if root_bracket is not None and not supplied:
        raise ValueError('root_bracket goes with a supplied sigma_a (the '
                         'critical_sigma_a root it brackets); the default path '
                         'resolves its own root')
    if sigma_a is None:
        crit = critical_sigma_a(medium, precursors, mesh.length, loop_time_s,
                                return_fraction, regions, **_lrkw(bc))
        sigma_vec = np.atleast_1d(
            np.asarray(crit[1] if isinstance(crit, tuple) else crit, dtype=float))
    else:
        sigma_vec = np.atleast_1d(np.asarray(sigma_a, dtype=float))
        if sigma_vec.shape != (G,) or np.any(sigma_vec < 0) \
                or not np.all(np.isfinite(sigma_vec)):
            raise ValueError('sigma_a must be a nonnegative scalar (1-group) or '
                             'one nonnegative finite value per group')
    scale = _sigma_scale(sigma_vec, p, absorbs)
    # Steady critical state (phi0 profile)
    _require_critical(reg, precursors, betas, chis, G, loop_time_s,
                      return_fraction, scale, supplied=supplied, **_bckw(bc))
    # The root both determinacy checks solve at (as in the static reference).
    bracket = _resolved_root(reg, precursors, betas, chis, G, loop_time_s,
                             return_fraction, scale, supplied, root_bracket,
                             mesh.length, **_bckw(bc))
    check_scale = scale if bracket is None else scale*_check_factor(bracket)
    offset = _root_offset(bracket)
    m0, mv0 = _steady_system(reg, precursors, betas, chis, G, loop_time_s,
                             return_fraction, scale, **_bckw(bc))
    c0 = _steady_null_coefficients(m0)
    sign, positive = _fundamental_sign(reg, c0, precursors, betas, chis,
                                       mesh.length, G, scale=scale, **_bckw(bc))
    if sign < 0:
        c0 = -c0
    # Use the SAME normalization as static_reference_cell_averages: the FV case
    # sources from the normalized static state, so the expm forcing (built on
    # this carried null vector) must use the same scale.
    cell_left0 = mesh.cell_centers-mesh.cell_widths/2
    cell_right0 = cell_left0+mesh.cell_widths
    steady0 = _cell_matrices(reg, cell_left0, cell_right0, precursors, 0.,
                             betas, chis, None, [], scale=scale)
    z0s = np.concatenate([c0, _affinite_state([])])
    av0 = _cell_averages(steady0, z0s, mesh, [2*g for g in range(G)])
    # The same determinacy check as the static reference, on these steady
    # cell averages, before positivity is acted on.
    _require_determined(reg, precursors, betas, chis, G, loop_time_s,
                        return_fraction, check_scale, mesh, av0, mesh.length,
                        offset, **_bckw(bc))
    if not positive:
        raise ValueError(_not_positive_message(supplied))
    nsf = _nu_sigma_f_per_cell(reg, mesh, G)
    norm = _production_integral(av0, nsf, mesh.cell_widths)
    if not np.isfinite(norm) or abs(norm) == 0:
        raise ValueError('degenerate steady state; cannot normalize')
    c0 = c0/norm
    # Dynamic transition with the steady w block and constant state
    Ttot = None
    for (x0, x1, pr) in reg:
        pr = dict(pr, sigma_a=pr['sigma_a']*scale)
        P = np.zeros((2*n+1, 2*n+1), dtype=complex)
        P[:n, :n] = _a_matrix(pr, precursors, omega, betas, chis)
        P[n:2*n, n:2*n] = _a_matrix(pr, precursors, 0., betas, chis)
        P[1, n] = delta_sigma_a
        Pk = la.expm(P*(x1-x0))
        Ttot = Pk if Ttot is None else Pk@Ttot
    assert Ttot is not None
    aff_vec = np.zeros(2*n+1, dtype=complex)
    aff_vec[n:2*n] = c0
    aff_vec[2*n] = 1.
    m, mv = _boundary_system(Ttot, aff_vec, n, G, precursors, omega, loop_time_s,
                             return_fraction, **_bckw(bc))
    coef = la.solve(m, mv)
    z0 = np.zeros(2*n+1, dtype=complex)
    z0[:n] = coef
    z0[n:2*n] = c0
    z0[2*n] = 1.
    cell_left = mesh.cell_centers-mesh.cell_widths/2
    cell_right = cell_left+mesh.cell_widths
    per_cell = []
    for x_a, x_b in zip(cell_left, cell_right):
        for (x0, x1, pr) in reg:
            if x_a >= x0-1e-9 and x_b <= x1+1e-9:
                pr = dict(pr, sigma_a=pr['sigma_a']*scale)
                P = np.zeros((2*n+1, 2*n+1), dtype=complex)
                P[:n, :n] = _a_matrix(pr, precursors, omega, betas, chis)
                P[n:2*n, n:2*n] = _a_matrix(pr, precursors, 0., betas, chis)
                P[1, n] = delta_sigma_a
                per_cell.append(P)
                break
    # phi_g lives at state index 2*g, not g
    av = _cell_averages(per_cell, z0, mesh, [2*g for g in range(G)])
    # The dynamic single-shooting solve amplifies roundoff like the steady
    # one, at a rate that grows with omega: check the returned response.
    err = _harmonic_error(reg, precursors, betas, chis, G, loop_time_s,
                          return_fraction, check_scale, omega, delta_sigma_a,
                          mesh, av, **_bckw(bc))
    if not err <= _NULL_TOL:
        raise ValueError(_harmonic_undetermined_message(err, omega, mesh.length,
                                                        offset))
    return av[0] if G == 1 else av


# ---------------------------------------------------------------------------
# nu_sigma_f criticality at fixed sigma_a
# ---------------------------------------------------------------------------

def _nu_scaled(medium: dict, regions, s: float) -> tuple[dict, list | None]:
    """The medium and regions with every nu_sigma_f multiplied by s."""
    def sc(md: dict) -> dict:
        return dict(md, nu_sigma_f=(np.asarray(md['nu_sigma_f'], dtype=float)*s).tolist()
                    if np.ndim(md['nu_sigma_f']) else float(md['nu_sigma_f'])*s)
    regs = None if regions is None else [dict(r, medium=sc(r['medium'])) for r in regions]
    return sc(medium), regs


_NU_MAX_STEPS = 40


def critical_nu_sigma_f(medium: dict, precursors: list[dict], length: float,
                        loop_time_s: float | None, return_fraction: float,
                        regions=None, tol: float = 1e-13, left: str = 'reflecting',
                        right: str = 'reflecting', *,
                        steady: str = 'single_shooting') -> float | tuple[float, np.ndarray]:
    """nu_sigma_f for which the flowing steady system is critical at the
    given sigma_a (held fixed), for the fundamental mode: every region's
    nu_sigma_f is multiplied by one common factor s (every group), and s
    solves f(s) = 1, f(s) the critical common sigma_a factor of
    critical_sigma_a for the system with nu_sigma_f*s (the root medium's
    critical sigma_a over its sigma_a for one group, the multi-group scale
    otherwise). The literature's criticality rule (Sigma_a fixed,
    nu_sigma_f adjusted: lecture 8 p. 9, ANE 90 Table 1).

    An outer root on critical_sigma_a, so the fundamental is the one that
    scan selects (its positivity, determinacy and root rules; ValueError
    when it raises at an iterate). f is increasing in s (the principal
    eigenvalue rises with fission and is matched by more absorption): the
    iteration starts at s = 1 and s = 1/f(1) (exact when f is proportional
    to s, as without leakage and precursor loss), takes secant steps
    (clipped to a factor 2) until f - 1 changes sign and refines that
    bracket with brentq (relative tolerance 4*tol, the scan's own root
    tolerance being tol). Faces and regions as in critical_sigma_a.
    Returns the root medium's nu_sigma_f for one group (a float), else
    (s, the root medium's per-group nu_sigma_f*s). steady: passed to every
    critical_sigma_a call ('single_shooting', the default, or
    'multiple_shooting', multigroup only: see critical_sigma_a and the
    comment above STEADY_PATHS; one group raises ValueError under it).
    Under 'multiple_shooting' the reach refusal of critical_sigma_a
    (q = eps/min_i loss_i > _MS_REACH_Q = 1e-9) is inherited at the first
    iterate, s = 1, before any det: q depends on u, the decay constants,
    the loop and L, not on nu_sigma_f, so every iterate would refuse
    alike; the ValueError names critical_sigma_a."""
    from scipy.optimize import brentq
    steady = _steady_arg(steady)
    p = _group_arrays(medium)
    G = p['G']
    if steady == 'multiple_shooting':
        _ms_multigroup_only(G, 'critical_nu_sigma_f')

    def f(s: float) -> float:
        med_s, reg_s = _nu_scaled(medium, regions, s)
        crit = critical_sigma_a(med_s, precursors, length, loop_time_s,
                                return_fraction, reg_s, tol=tol, left=left,
                                right=right, steady=steady)
        if isinstance(crit, tuple):
            return float(crit[0])
        return float(crit)/float(p['sigma_a'][0])

    s_a, f_a = 1.0, f(1.0)
    if f_a == 1.:
        s = 1.0
    else:
        s_b = 1.0/f_a
        f_b = f(s_b)
        steps = 0
        while (f_a-1.)*(f_b-1.) > 0.:
            steps += 1
            if steps > _NU_MAX_STEPS:
                raise ValueError('critical_nu_sigma_f: no sign change of f(s) - 1 '
                                 f'found in {_NU_MAX_STEPS} steps (last s = {s_b:g}, '
                                 f'f = {f_b:.6g})')
            if f_b != f_a:
                s_new = s_b-(f_b-1.)*(s_b-s_a)/(f_b-f_a)
            else:
                s_new = 2.*s_b if f_b < 1. else 0.5*s_b
            s_new = min(max(s_new, 0.5*s_b), 2.*s_b)
            s_a, f_a, s_b = s_b, f_b, s_new
            f_b = f(s_b)
        if f_b == 1.:
            s = s_b
        else:
            lo, hi = sorted((s_a, s_b))
            s = float(brentq(lambda t: f(t)-1., lo, hi, xtol=1e-300,
                             rtol=max(4.*tol, 4.*np.finfo(float).eps),
                             maxiter=200))
    nsf = p['nu_sigma_f']*s
    return float(nsf[0]) if G == 1 else (float(s), nsf)


# ---------------------------------------------------------------------------
# exact point-source response and Green's function (matrix exponential)
# ---------------------------------------------------------------------------

def point_source_response(medium: dict, precursors: list[dict], length: float,
                          loop_time_s: float | None, return_fraction: float, x,
                          x0: float, omega: float = 0.0, *, group=None,
                          family=None, regions=None, left: str = 'reflecting',
                          right: str = 'reflecting',
                          strength: complex = 1.0) -> dict:
    """Exact msrnoise response, at the points x, to a point source of
    `strength` (a unit source density integrated over x: + strength *
    delta(x - x0)) at 0 < x0 < L, in neutron group `group` or on the
    conservative row of precursor family `family` (exactly one; see the
    comment above GREEN_FORMS), at omega (any criticality: a source problem,
    as steady_source_cell_averages; the medium's sigma_a as given). The
    state (phi_g, J_g, C_i), J = +D phi', jumps at x0 by [J_group] =
    -strength or [C_family] = +strength/u and is otherwise propagated
    exactly, by multiple shooting: the regions, split at x0, are cut into
    segments of at most min(_MS_SEG, _MS_GROWTH/rate) cm (_ms_layout, rate =
    max|Re eig(A(omega))| of the region: no segment amplifies roundoff by
    more than exp(_MS_GROWTH)), the node states solve one sparse system of
    the segment transitions (the jump on the transition into the node at
    x0) and the boundary rows of _boundary_system (faces left / right:
    'reflecting' or 'zero_flux'; the loop rows C_i(0) = H_i(omega) C_i(L)),
    and each point is propagated from the node at or left of it (at most
    one segment; at x0 itself the node holds the downstream state, the
    value of a jumping component after the jump). Single shooting over the
    whole slab is not used: on stiff media (an LWR thermal group,
    sqrt(Sigma_a/D) ~ 0.7 /cm over 370 cm) its boundary system is singular
    to machine precision. ValueError when the layout needs more than
    _MS_MAX_SEGS segments or the system is exactly singular. Returns
    {'phi': (G, nx) (1-D for one group), 'J': as phi, 'C': (C, nx)}."""
    bc = _expm_bc(left, right)
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    kind, k = _source_kind(G, C, group, family)
    betas, chis = _precursor_arrays(precursors, G)
    check_precursors(precursors)
    reg = _region_tables(regions, length, G, medium)
    x0 = float(x0)
    if not (np.isfinite(x0) and 0. < x0 < length):
        raise ValueError(f'x0 = {x0!r} must lie inside the slab, 0 < x0 < {length:g}')
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    if xs.ndim != 1 or not np.all(np.isfinite(xs)) or np.any(xs < 0.) \
            or np.any(xs > length):
        raise ValueError(f'x must be finite points in [0, {length:g}]')
    n = 2*G+C
    jump = np.zeros(n, dtype=complex)
    if kind == 'neutron':
        jump[2*k+1] = -complex(strength)
    else:
        jump[2*G+k] = complex(strength)/p['u']
    pieces: list = []
    for a, b, pr in reg:                    # x0 becomes a piece (and node) boundary
        pieces += [(a, x0, pr), (x0, b, pr)] if a < x0 < b else [(a, b, pr)]
    mats = [_a_matrix(pr, precursors, omega, betas, chis) for _, _, pr in pieces]
    layout = _ms_layout(pieces, [_growth_rate(a) for a in mats])
    if layout is None:
        raise ValueError('point_source_response: the medium is too stiff for the '
                         f'multiple-shooting layout (over {_MS_MAX_SEGS} segments)')
    segs, hs = layout
    trans = [la.expm(mats[r]*hs[r]) for r in range(len(pieces))]
    nn = len(segs)+1
    rows: list = []
    cols: list = []
    vals: list = []
    for g in range(G):
        k0, kL = _face_component(bc, g)
        rows += [g, G+g]
        cols += [k0, (nn-1)*n+kL]
        vals += [1., 1.]
    for i, pr in enumerate(precursors):
        hl = 0. if loop_time_s is None else loop_transfer(
            omega, pr['lambda'], loop_time_s, return_fraction)
        rows += [2*G+i, 2*G+i]
        cols += [2*G+i, (nn-1)*n+2*G+i]
        vals += [1., -hl]
    big = _ms_matrix(rows, cols, vals, [trans[r] for r, _ in segs], n, nn)
    j0 = next(j for j, (r, xn) in enumerate(segs) if pieces[r][0] == x0 and xn == x0)
    rhs = np.zeros(n*nn, dtype=complex)
    rhs[n*j0:n*(j0+1)] = jump               # y_j0 - E y_(j0-1) = jump (x0+)
    try:
        y = splu(big).solve(rhs).reshape(nn, n)
    except RuntimeError:                    # exactly singular in floating point
        raise ValueError('point_source_response: the source problem is singular at '
                         f'omega = {omega:g} (a critical system at omega = 0?)') from None
    starts = np.array([xn for _, xn in segs])
    out = np.empty((xs.size, n), dtype=complex)
    for q, xq in enumerate(xs):
        jn = _ms_node(segs, float(xq), starts=starts)
        r, xn = segs[jn]
        out[q] = la.expm(mats[r]*(float(xq)-xn))@y[jn]
    phi = out[:, [2*g for g in range(G)]].T
    J = out[:, [2*g+1 for g in range(G)]].T
    return dict(phi=(phi[0] if G == 1 else phi), J=(J[0] if G == 1 else J),
                C=out[:, 2*G:].T)


def green_function(medium: dict, precursors: list[dict], length: float,
                   loop_time_s: float | None, return_fraction: float, x,
                   x0: float, omega: float, *, form: str, group=None, family=None,
                   regions=None, left: str = 'reflecting',
                   right: str = 'reflecting') -> dict:
    """Exact Green's function of the flowing noise equations at the points
    x for a point source at x0 (point_source_response with unit strength):
    G_D = -response (form='D', the equation multiplied by D, L G = I delta);
    form='grad2' (each neutron row divided by its D) multiplies a
    neutron-source column (group j) by D_j at x0, and leaves a
    precursor-source column unchanged (see the comment above GREEN_FORMS;
    msrnoise.literature: one group G_grad2 = D G_D). form has no default.
    x0 on a region interface is refused for form='grad2' (D_j is two-valued
    there). Returns {'phi': (G, nx) (1-D for one group), 'C': (C, nx)}.
    At very high salt speeds the accuracy falls: on closed circuits at 1e+7
    to 1e+9 cm/s the result was 1e-9 to 1.9e-6 (relative) off a
    high-precision reference."""
    _green_form(form)
    r = point_source_response(medium, precursors, length, loop_time_s,
                              return_fraction, x, x0, omega, group=group,
                              family=family, regions=regions, left=left,
                              right=right)
    f = -1.0
    if form == 'grad2' and group is not None:
        p = _group_arrays(medium)
        reg = _region_tables(regions, length, p['G'], medium)
        inside = [q for a, b, q in reg if a < x0 < b]
        if not inside:
            raise ValueError(f'x0 = {x0:g} lies on a region interface: D of the '
                             "source group is two-valued there, so form='grad2' "
                             "is undefined (use form='D')")
        f = -float(inside[0]['D'][int(group)])
    return dict(phi=np.asarray(r['phi'])*f, C=np.asarray(r['C'])*f)


# ---------------------------------------------------------------------------
# exact propagating-perturbation forcing
# ---------------------------------------------------------------------------
#
# A perturbation carried by the fuel, dX(x, omega) = dX exp(-i k x) (k =
# omega/u: ANE 90 Eqs. (50), (51), (55); phase origin at the inlet face x = 0),
# forces the noise equations with a source linear in the critical steady
# state z_s = (phi0_g, J0_g, C0_i): b(x) = exp(-i k x) B z_s(x). Since z_s' =
# A_0 z_s, the modulated state w(x) = exp(-i k x) z_s(x) obeys
# w' = (A_0 - i k I) w, so the dynamic state y and w together solve the
# constant-coefficient system [y; w]' = [[A_omega, B], [0, A_0 - i k I]] [y; w]
# per region: the source is carried exactly (no sampling of the shape or of
# phi0 at cell centres). B, per region (_propagating_block), from the
# amplitudes dSigma_a,g, dnu_sigma_f,h and du:
#   J_g' row (minus the neutron source b_n,g):
#     + dSigma_a,g phi0_g - chi_p,g sum_h (1 - beta_h) dnu_sigma_f,h phi0_h;
#   C_i' row (the ODE form b_C,i/u of the conservative-row source b_C,i):
#     b_C,i = sum_h beta_ih dnu_sigma_f,h phi0_h - du dC0_i/dx,
#     dC0_i/dx = (sum_h beta_ih nu_sigma_f,h phi0_h - lambda_i C0_i)/u
#   (the velocity source S_C = -du dC0/dx of ANE 90 Eqs. (21), (57), the
#   non-conservative form of the paper's Eq. (3): the term -C0 d(du)/dx of a
#   conservative linearization is absent, as in the paper; the loop transit
#   time is not modulated: the inlet keeps C(0) = H_i(omega) C(L)).
#
#   Two keywords change these choices; the defaults leave everything here
#   unchanged bit for bit:
#
#   velocity_form='conservative' replaces the precursor-row source with
#   S_C^P = -(du C0)' = S_C^A + i k du exp(-i k x) C0: the ODE block gains
#   + i k du/u on the C_i' diagonal (the w state's C_i component is
#   exp(-i k x) C0_i), and the form's face terms enter as an inlet addition
#   q_in per family (q_in^(P,unmod) = (du/u)[H_i(omega) exp(-i k L)
#   C0_i(L) - C0_i(0)], C0_i(0) = H_i(0) C0_i(L)) added on rhs[2G+i] of the
#   dynamic boundary rows. The returned source_c carries the interior term
#   automatically (it is computed from the same block); the returned
#   source_inlet is q_in.
#
#   loop_transit='modulated' carries du through the loop, du(t) = du
#   exp(-i k (L + t)): the loop ODE contributes Lambda_i, and the
#   returning pattern exp(-i k (L + ell)) jumping onto the fresh inlet value
#   adds an inlet term; q_in is then r Lambda_i^A (advective) or
#   r Lambda_i^P + (du/u)(exp(-i k (L+ell)) - 1) C0_i(0) (conservative),
#   again on rhs[2G+i]. loop_time_s=None refuses 'modulated'.

PROPAGATING_FORCING = ('sigma_a', 'nu_sigma_f', 'u')

VELOCITY_FORMS = ('advective', 'conservative')
LOOP_TRANSITS = ('unmodulated', 'modulated')


def _velocity_options(velocity_form: str, loop_transit: str,
                      loop_time_s) -> tuple[bool, bool]:
    """Validate the opt-in velocity-form options: unknown
    values raise, and 'modulated' requires a loop (loop_time_s not None).
    Returns (cons, mod)."""
    if velocity_form not in VELOCITY_FORMS:
        raise ValueError(f"velocity_form must be one of {VELOCITY_FORMS} "
                         f"(got {velocity_form!r})")
    if loop_transit not in LOOP_TRANSITS:
        raise ValueError(f"loop_transit must be one of {LOOP_TRANSITS} "
                         f"(got {loop_transit!r})")
    cons = velocity_form == 'conservative'
    mod = loop_transit == 'modulated'
    if mod and loop_time_s is None:
        raise ValueError("loop_transit='modulated' requires a loop "
                         '(loop_time_s not None)')
    return cons, mod


def _loop_e(kappa: float, ell: float) -> complex:
    """E(kappa) = expm1(i kappa ell)/(i kappa) of the modulated loop transit;
    exactly ell when kappa*ell == 0."""
    z = kappa*ell
    if z == 0.:
        return complex(ell)
    return np.expm1(1j*z)/(1j*kappa)


def _source_inlet_arg(source_inlet, C: int) -> np.ndarray | None:
    """Validate an inlet addition q_in per precursor family:
    None (default; the code path not entered) or one finite complex
    value per family, shape (C,)."""
    if source_inlet is None:
        return None
    a = np.asarray(source_inlet, dtype=complex)
    if a.shape != (C,):
        raise ValueError(f'source_inlet must be one value per precursor '
                         f'family (shape ({C},); got shape {a.shape})')
    if not np.all(np.isfinite(a)):
        raise ValueError('source_inlet must be finite')
    return a


def _forcing_amplitudes(forcing, G: int) -> tuple[np.ndarray, np.ndarray, float]:
    """(dSigma_a (G,), dnu_sigma_f (G,), du) of a propagating forcing dict:
    keys among PROPAGATING_FORCING (absolute amplitudes: 1/cm, 1/cm, cm/s;
    a missing key is 0), sigma_a and nu_sigma_f a scalar (the same in every
    group) or one value per group, u a scalar; finite and real (ValueError
    otherwise, a complex value of zero imaginary part included, and for an
    empty or all-zero forcing)."""
    if not isinstance(forcing, dict) or not forcing:
        raise ValueError(f'forcing must be a non-empty dict with keys among '
                         f'{PROPAGATING_FORCING} (absolute amplitudes)')
    unknown = sorted(set(forcing)-set(PROPAGATING_FORCING))
    if unknown:
        raise ValueError(f'unknown forcing key(s) {unknown}; known: {PROPAGATING_FORCING}')

    def per_group(name: str) -> np.ndarray:
        raw = forcing.get(name, 0.)
        if np.iscomplexobj(raw):
            raise ValueError(f'forcing {name} must be real (an absolute amplitude, 1/cm)')
        a = np.asarray(raw, dtype=float)
        if a.ndim == 0:
            a = np.full(G, float(a))
        elif a.shape != (G,):
            raise ValueError(f'forcing {name}: a scalar or one value per group (G = {G})')
        if not np.all(np.isfinite(a)):
            raise ValueError(f'forcing {name} must be finite')
        return a
    dsa, dnsf = per_group('sigma_a'), per_group('nu_sigma_f')
    du = forcing.get('u', 0.)
    if not (np.isscalar(du) and np.isreal(du) and not np.iscomplexobj(du) and np.isfinite(du)):
        raise ValueError('forcing u must be a finite real scalar (cm/s)')
    du = float(du)
    if not (np.any(dsa != 0) or np.any(dnsf != 0) or du != 0):
        raise ValueError('forcing: every amplitude is zero')
    return dsa, dnsf, du


def _propagating_block(p: dict, precursors: list[dict], betas: np.ndarray,
                       dsa: np.ndarray, dnsf: np.ndarray, du: float,
                       extra_c: complex = 0.0) -> np.ndarray:
    """The block B of one region (see the comment above PROPAGATING_FORCING):
    the derivative rows of the dynamic state forced by the modulated steady
    state w = exp(-i k x) (phi0_g, J0_g, C0_i). extra_c: the
    conservative velocity form's + i k du/u on the C_i' diagonal (0.0 on the
    advective default)."""
    G, C = p['G'], len(precursors)
    n = 2*G+C
    u = p['u']
    chi_p, nsf = p['chi_prompt'], p['nu_sigma_f']
    births = [float(betas[:, h].sum()) for h in range(G)]
    B = np.zeros((n, n), dtype=complex)
    for g in range(G):
        B[2*g+1, 2*g] += dsa[g]
        for h in range(G):
            B[2*g+1, 2*h] += -chi_p[g]*dnsf[h]+chi_p[g]*births[h]*dnsf[h]
    for i, pr in enumerate(precursors):
        for h in range(G):
            B[2*G+i, 2*h] = betas[i, h]*dnsf[h]/u-du*betas[i, h]*nsf[h]/(u*u)
        B[2*G+i, 2*G+i] = du*pr['lambda']/(u*u)+extra_c
    return B


def _critical_steady_checks(medium: dict, precursors: list[dict], mesh: Mesh1D,
                            loop_time_s, return_fraction: float, regions, sigma_a,
                            root_bracket, bc: tuple[str, str],
                            steady: str = 'single_shooting') -> dict:
    """The steady-state checks of harmonic_reference_cell_averages, in the same
    order (fission present, absorbing groups, the default critical_sigma_a
    scan or a supplied sigma_a, criticality, the resolved root, the
    single-shooting null state, its determinacy at the check root, then
    positivity): ValueError as there. Returns dict(reg, G, C, betas, chis,
    scale, check_scale, offset, sigma_vec). steady='multiple_shooting': the
    checks of the multiple-shooting steady path instead (_ms_critical_steady,
    its estimate over the probe points and the _sampled_cells; see the
    comment above STEADY_PATHS)."""
    if steady == 'multiple_shooting':
        left0 = mesh.cell_centers-mesh.cell_widths/2
        st = _ms_critical_steady(medium, precursors, mesh.length, loop_time_s,
                                 return_fraction, regions, sigma_a, root_bracket, bc,
                                 'propagating_reference_cell_averages',
                                 cells=[(left0[i], mesh.cell_widths[i])
                                        for i in _sampled_cells(mesh)])
        return {key: st[key] for key in ('reg', 'G', 'C', 'betas', 'chis', 'scale',
                                         'check_scale', 'offset', 'sigma_vec')}
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    reg = _region_tables(regions, mesh.length, G, medium)
    _require_fission(reg)
    absorbs = _absorbing_groups(p, reg)
    supplied = sigma_a is not None
    if root_bracket is not None and not supplied:
        raise ValueError('root_bracket goes with a supplied sigma_a (the '
                         'critical_sigma_a root it brackets); the default path '
                         'resolves its own root')
    if sigma_a is None:
        crit = critical_sigma_a(medium, precursors, mesh.length, loop_time_s,
                                return_fraction, regions, **_lrkw(bc))
        sigma_vec = np.atleast_1d(
            np.asarray(crit[1] if isinstance(crit, tuple) else crit, dtype=float))
    else:
        sigma_vec = np.atleast_1d(np.asarray(sigma_a, dtype=float))
        if sigma_vec.shape != (G,) or np.any(sigma_vec < 0) \
                or not np.all(np.isfinite(sigma_vec)):
            raise ValueError('sigma_a must be a nonnegative scalar (1-group) or '
                             'one nonnegative finite value per group')
    scale = _sigma_scale(sigma_vec, p, absorbs)
    _require_critical(reg, precursors, betas, chis, G, loop_time_s,
                      return_fraction, scale, supplied=supplied, **_bckw(bc))
    bracket = _resolved_root(reg, precursors, betas, chis, G, loop_time_s,
                             return_fraction, scale, supplied, root_bracket,
                             mesh.length, **_bckw(bc))
    check_scale = scale if bracket is None else scale*_check_factor(bracket)
    offset = _root_offset(bracket)
    m0, _ = _steady_system(reg, precursors, betas, chis, G, loop_time_s,
                           return_fraction, scale, **_bckw(bc))
    c0 = _steady_null_coefficients(m0)
    sign, positive = _fundamental_sign(reg, c0, precursors, betas, chis,
                                       mesh.length, G, scale=scale, **_bckw(bc))
    if sign < 0:
        c0 = -c0
    left0 = mesh.cell_centers-mesh.cell_widths/2
    steady0 = _cell_matrices(reg, left0, left0+mesh.cell_widths, precursors, 0.,
                             betas, chis, None, [], scale=scale)
    av0 = _cell_averages(steady0, np.concatenate([c0, _affinite_state([])]), mesh,
                         [2*g for g in range(G)])
    _require_determined(reg, precursors, betas, chis, G, loop_time_s,
                        return_fraction, check_scale, mesh, av0, mesh.length,
                        offset, **_bckw(bc))
    if not positive:
        raise ValueError(_not_positive_message(supplied))
    return dict(reg=reg, G=G, C=C, betas=betas, chis=chis, scale=scale,
                check_scale=check_scale, offset=offset, sigma_vec=sigma_vec)


def _propagating_solve(regions, precursors, betas, chis, G: int, loop_time_s,
                       return_fraction: float, scale, omega: float, k: float,
                       amps: tuple, bc: tuple[str, str], refine: int = 1,
                       velocity_form: str = 'advective',
                       loop_transit: str = 'unmodulated') -> dict | None:
    """Multiple-shooting solve of the forced system of the comment above
    PROPAGATING_FORCING: the steady null state at the nodes
    (_ms_steady_nodes, segments of at most _MS_GROWTH e-folds of the faster
    of A_omega and A_0; refine as _ms_layout), normalized to a unit fission
    production integral (which also fixes its phase), modulated to
    w_j = exp(-i k x_j) s_j, and the dynamic node states y from
    y_{j+1} = E11_r y_j + E12_r w_j, E_r = expm([[A_omega, B_r],
    [0, A_0 - i k I]] h_r), under the dynamic boundary rows of
    _boundary_system (faces bc; C_i(0) = H_i(omega) C_i(L)); sparse LU.
    Returns dict(segs, mats, rates, nodes (nodes, 2n): [y, w], source_inlet
    (C,) complex, the inlet addition q_in) or None when
    the layout gives up, the system is singular or the production integral
    is not finite and nonzero."""
    C = len(precursors)
    n = 2*G+C
    dsa, dnsf, du = amps
    cons, mod = _velocity_options(velocity_form, loop_transit, loop_time_s)
    extra_c = 1j*k*du/regions[0][2]['u'] if cons else 0.0+0.0j
    a_w = [_a_matrix(_scaled(p, scale), precursors, omega, betas, chis)
           for _, _, p in regions]
    a_0 = [_a_matrix(_scaled(p, scale), precursors, 0., betas, chis)
           for _, _, p in regions]
    rates = [max(_growth_rate(aw), _growth_rate(a0)) for aw, a0 in zip(a_w, a_0)]
    ms = _ms_steady_nodes(regions, precursors, betas, chis, G, loop_time_s,
                          return_fraction, scale, rates=rates, refine=refine,
                          **_bckw(bc))
    if ms['y'] is None:
        return None
    segs, hs, s = ms['segs'], ms['hs'], ms['y']
    prod = 0.+0.j
    for r, (_, _, p) in enumerate(regions):
        W = np.zeros((n+1, n+1), dtype=complex)
        W[:n, :n] = a_0[r]
        for g in range(G):
            W[n, 2*g] = p['nu_sigma_f'][g]
        Ew = la.expm(W*hs[r])
        for j, (rr, _) in enumerate(segs):
            if rr == r:
                prod += (Ew@np.append(s[j], 0.))[n]
    if not (np.isfinite(prod) and prod != 0):
        return None
    s = s/prod
    xn = np.array([sg[1] for sg in segs]+[regions[-1][1]])
    w = s*np.exp(-1j*k*xn)[:, None]
    mats, e11, e12 = [], [], []
    for r, (_, _, p) in enumerate(regions):
        P = np.zeros((2*n, 2*n), dtype=complex)
        P[:n, :n] = a_w[r]
        P[:n, n:] = _propagating_block(p, precursors, betas, dsa, dnsf, du,
                                       extra_c=extra_c)
        P[n:, n:] = a_0[r]-1j*k*np.eye(n)
        E = la.expm(P*hs[r])
        mats.append(P)
        e11.append(E[:n, :n])
        e12.append(E[:n, n:])
    nn = len(segs)+1
    rows: list = []
    cols: list = []
    vals: list = []
    for g in range(G):
        k0, kL = _face_component(bc, g)
        rows += [g, G+g]
        cols += [k0, (nn-1)*n+kL]
        vals += [1., 1.]
    for i, pr in enumerate(precursors):
        hl = 0. if loop_time_s is None else loop_transfer(
            omega, pr['lambda'], loop_time_s, return_fraction)
        rows += [2*G+i, 2*G+i]
        cols += [2*G+i, (nn-1)*n+2*G+i]
        vals += [1., -hl]
    big = _ms_matrix(rows, cols, vals, [e11[r] for r, _ in segs], n, nn)
    rhs = np.zeros(n*nn, dtype=complex)
    for j, (r, _) in enumerate(segs):
        rhs[n*(j+1):n*(j+2)] = e12[r]@w[j]
    if cons or mod:
        # The inlet addition q_in of the conservative form's face terms
        # and of the modulated loop transit, computed from this solve's
        # own normalized steady nodes: exp(-i k L) C0_i(L) =
        # w_last[2G+i], C0_i(0) = w_0[2G+i].  It enters as rhs[2G+i] of the
        # precursor boundary rows, dC_i(0+) = H_i(omega) dC_i(L-) + q_in,i.
        u = regions[0][2]['u']
        L = regions[-1][1]
        ell = u*loop_time_s if mod else 0.
        kappa = omega/u-k
        for i, pr in enumerate(precursors):
            lam = pr['lambda']
            last_i = w[-1][2*G+i]          # exp(-i k L) C0_i(L)
            first_i = w[0][2*G+i]          # C0_i(0)
            q = 0.+0.j
            if mod:
                e_loop = _loop_e(kappa, ell)
                lam_tot = lam/u + (1j*k if cons else 0.)
                q = return_fraction*(du/u)*lam_tot*last_i \
                    *np.exp(-(lam+1j*omega)*loop_time_s)*e_loop
                if cons:
                    q += (du/u)*(np.exp(-1j*k*(L+ell))-1.)*first_i
            if cons and not mod:
                # An open inlet keeps the face terms with H_i(omega) = 0 and
                # C0_i(0) = 0 (the steady's own inlet condition), so q = 0
                # exactly: the solve's own node C0_i(0) is
                # pinned to 0 only to roundoff, so the face terms are evaluated
                # only on a closed loop, where both are nonzero.
                if loop_time_s is not None:
                    q = (du/u)*(loop_transfer(omega, lam, loop_time_s,
                                              return_fraction)*last_i-first_i)
            if q != 0.:
                rhs[2*G+i] = q
    q_in = np.zeros(C, dtype=complex)
    for i in range(C):
        q_in[i] = rhs[2*G+i]
    try:
        y = splu(big).solve(rhs).reshape(nn, n)
    except RuntimeError:            # exactly singular in floating point
        return None
    if not np.all(np.isfinite(y)):
        return None
    return dict(segs=segs, mats=mats, rates=rates, nodes=np.hstack([y, w]),
                source_inlet=q_in)


def _component_discrepancy(a: np.ndarray, b: np.ndarray) -> float:
    """Largest |a - b| of each column relative to that column's largest |b|,
    worst column (columns that vanish in both are skipped; inf when b
    vanishes alone or a value is not finite)."""
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float('inf')
    worst = 0.
    for c in range(a.shape[1]):
        num = float(np.abs(a[:, c]-b[:, c]).max())
        den = float(np.abs(b[:, c]).max())
        if den == 0.:
            if num != 0.:
                return float('inf')
            continue
        worst = max(worst, num/den)
    return worst


def propagating_reference_cell_averages(medium: dict, precursors: list[dict],
                                        mesh: Mesh1D, omega: float, loop_time_s,
                                        return_fraction: float, forcing: dict, *,
                                        k: float | None = None, x=None, regions=None,
                                        sigma_a: float | np.ndarray | None = None,
                                        root_bracket=None, left: str = 'reflecting',
                                        right: str = 'reflecting',
                                        steady: str = 'single_shooting',
                                        velocity_form: str = 'advective',
                                        loop_transit: str = 'unmodulated') -> dict:
    """Exact response to a propagating perturbation (
    the forcing of ANE 90 Eqs. (20)-(21), (50)-(51), (55)-(57)): the
    amplitudes ``forcing`` = {'sigma_a': dSigma_a, 'nu_sigma_f':
    dnu_sigma_f, 'u': du} (absolute, any subset; sigma_a and nu_sigma_f a
    scalar or one value per group, the same in every region) modulated by
    exp(-i k x), k = omega/u (default: carried with the fuel; any real k,
    k = 0 an in-phase uniform perturbation), about the critical steady state
    at omega != 0. The source b = exp(-i k x) B z_s(x) is carried exactly by
    the augmented block of the comment above PROPAGATING_FORCING, on the
    neutron rows (absorption, prompt fission with the spectrum chi_prompt)
    and the precursor rows (delayed fission, the velocity term -du dC0/dx),
    in the ODE form b_C/u.

    Options (both keyword-only, default the ANE 90 form,
    bit for bit):
    velocity_form: 'advective' (default; S_C = -du C0', the non-conservative
    form of the paper) or 'conservative' (S_C = -(du C0)' = S_C^A + i k du
    exp(-i k x) C0 in the interior, plus the face terms: an inlet
    addition q_in per family, returned as source_inlet and applied in the
    FV and per-cell-expm solves by the new source_inlet keyword). du must be
    nonzero for a non-default option (ValueError otherwise).
    loop_transit: 'unmodulated' (default; the inlet keeps
    C_i(0) = H_i(omega) C_i(L)) or 'modulated' (du carried through the loop
    as du exp(-i k (L+t)): the loop ODE term Lambda_i and an inlet
    jump, again folded into source_inlet; a loop is required: with
    loop_time_s = None it raises ValueError). Returned source_inlet (C,)
    complex: exactly zero on the default path. The returned source_c +
    source_inlet drive the FV route exactly (the FV block is unchanged,
    q_in enters as (u/dx_0) q_in on cell 0 of family i; docs/METHODS.md,
    "A fluctuation of the salt speed"); the conservative form with a
    fluid-carried du rests on a carrier-density change that is not modeled
    (it is a sensitivity option).

    Steady state: the checks of harmonic_reference_cell_averages
    (_critical_steady_checks: the default critical_sigma_a scan or a
    supplied, critical sigma_a with optional root_bracket; criticality,
    determinacy and positivity, ValueError as there); the state forcing the
    response is the multiple-shooting null state normalized to a unit fission
    production integral, sum_g int nu_sigma_f,g phi0_g dx = 1. Solve: by
    multiple shooting (_propagating_solve; robust at high omega, where the
    single-shooting dynamic solve of harmonic_reference_cell_averages would
    amplify roundoff by exp(rate L)). Check: the same problem re-solved with
    every segment halved (refine 2) at the check root (_check_factor, as the
    harmonic reference), compared at the _sampled_cells and the points x:
    1.25 x the largest difference of each component (every group's flux and
    every family's C) relative to that component's own maximum, worst
    component; above _NULL_TOL = 1e-3: ValueError ("numerically
    undetermined"). source_inlet has no limit of its own: an error of it in
    one of the two solves is covered through its effect on the response, not
    to 1e-3 of itself. An error that both solves share is not seen, so the
    true error of an accepted response can exceed 1e-3: up to 6e-2 was found
    with loop_transit='modulated' above about 5e+3 cm/s at low omega, and it
    does so for every option, the default included, below about 1e-7 rad/s.
    Example (one group, advective, modulated): u = 5.6e+7 cm/s and omega =
    4.4e-5 rad/s give a true error of 5.7e-2 at an error_estimate of 8.8e-5.
    Checked range (one group): u = 1 to 1000 cm/s, loop time 0.5 to 100 s,
    omega = 1e-5 to 1e+3 rad/s, 1 to 6 families, total delayed fraction
    2.5e-3 to 1.6e-2; the largest true error of 583 accepted calls was
    5.9e-5. ValueError for omega = 0 (a critical system has no response
    there), a non-finite omega or k, an invalid forcing, points outside
    [0, L], and a layout over _MS_MAX_SEGS segments or a singular system.

    Returns dict: phi (cell averages; 1-D for one group, else (G, n)), C
    (per family), phi_x / C_x (point values at x, (G, nx) or 1-D for one
    group, and (C, nx); None without x), source_n ((G, n), every G), source_c
    (per family) the exact cell averages of the continuous source,
    and source_inlet ((C,) complex) the exact inlet addition q_in of the
    face terms (zeros on the default path),
    in the layout and convention of solve_coupled / solve_coupled_arrays
    and steady_source_cell_averages (source_n on the neutron balance,
    source_c on the conservative precursor row, b_C, not divided by u), so
    a finite-volume or per-cell-source solve can be driven by the same
    continuous source; sigma_a (the critical value used), k, error_estimate.
    Faces left / right: 'reflecting' (default) or 'zero_flux'.

    steady: 'single_shooting' (default; the steady checks above) or
    'multiple_shooting' (multigroup only, opt-in; see the comment above
    STEADY_PATHS): the steady checks of that path instead, i.e. the default
    sigma_a from critical_sigma_a(..., steady='multiple_shooting'), the
    multiple-shooting criticality test across sigma_a*(1 -+ 1e-5), the
    resolved root as above, and the multiple-shooting steady state's
    determinacy (1.25 x the per-group difference from the solve with every
    segment halved, over the probe points and the sampled cells, at most
    _NULL_TOL) and positivity beyond that estimate in every group; ValueError
    on each, and for one group. Beyond the path's reach (q = eps/min_i
    loss_i > _MS_REACH_Q = 1e-9, loss_i = 1 - r exp(-lambda_i (loop_time_s
    + L/u)), every family; see critical_sigma_a and the comment above
    STEADY_PATHS) it raises ValueError before any steady det, LU or solve,
    a supplied sigma_a (with or without root_bracket) included, and so
    does it beyond the precursor density's reach (Q_C = q T/(beta_T L) >
    _MS_REACH_QC = 1e-5; beta_T the smallest total delayed fraction of a
    fissile group; an open inlet, return_fraction 0, no family, or no
    fissile group with B_h > 0 give Q_C = 0), named after this function,
    before any steady det, LU or solve likewise. The
    response solve and its check are the ones above (multiple shooting on
    both paths). With regions, every mesh cell must lie inside one region
    (within the 1e-9 cm of the cell-matrix rule): a cell straddling a region
    boundary raises ValueError('mesh cells must align with region
    boundaries') before any det or solve, on both steady paths; u <= 0
    raises ValueError before the default k = omega/u is formed."""
    bc = _expm_bc(left, right)
    steady = _steady_arg(steady)
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    omega = float(omega)
    if not np.isfinite(omega) or omega == 0.:
        raise ValueError('omega must be finite and nonzero: a critical system has no '
                         'harmonic response at omega = 0')
    if float(p['u']) <= 0:
        raise ValueError('flowing reference requires positive velocity; for u = 0 use '
                         'msrnoise.uzero, or operators and reference for the one-group '
                         'stagnant problem')
    k = omega/float(p['u']) if k is None else float(k)
    if not np.isfinite(k):
        raise ValueError('k must be finite (rad/cm)')
    cons, mod = _velocity_options(velocity_form, loop_transit, loop_time_s)
    amps = _forcing_amplitudes(forcing, G)
    if (cons or mod) and amps[2] == 0.:
        raise ValueError('a non-default velocity option (velocity_form= '
                         "'conservative' or loop_transit='modulated') "
                         'requires a nonzero velocity amplitude (forcing u)')
    check_precursors(precursors)
    xs = None
    if x is not None:
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        if xs.ndim != 1 or not np.all(np.isfinite(xs)) or np.any(xs < 0.) \
                or np.any(xs > mesh.length):
            raise ValueError(f'x must be finite points in [0, {mesh.length:g}]')
    if regions is not None:
        # every mesh cell inside one region, before any det or solve on
        # either steady path (the multiple-shooting cell integrals take a
        # cell's region at its midpoint)
        _nu_sigma_f_per_cell(_region_tables(regions, mesh.length, G, medium), mesh, G)
    st = _critical_steady_checks(medium, precursors, mesh, loop_time_s,
                                 return_fraction, regions, sigma_a, root_bracket, bc,
                                 steady)
    reg, betas, chis = st['reg'], st['betas'], st['chis']
    n = 2*G+C
    extra_c = 1j*k*amps[2]/p['u'] if cons else 0.0+0.0j
    comps = [2*g for g in range(G)]+[2*G+i for i in range(C)]
    left_edges = mesh.cell_centers-mesh.cell_widths/2

    def solve(scale, refine):
        sol = _propagating_solve(reg, precursors, betas, chis, G, loop_time_s,
                                 return_fraction, scale, omega, k, amps, bc, refine,
                                 velocity_form=velocity_form,
                                 loop_transit=loop_transit)
        if sol is None:
            raise ValueError('propagating_reference_cell_averages: no multiple-shooting '
                             f'solution at omega = {omega:g} rad/s (a medium too stiff '
                             f'for the layout, over {_MS_MAX_SEGS} segments, a singular '
                             'system or a vanishing production integral)')
        return sol
    sol = solve(st['scale'], 1)
    cells = [(left_edges[i], mesh.cell_widths[i]) for i in range(mesh.n_cells)]
    av = _ms_cells(reg, sol['segs'], sol['mats'], sol['rates'], sol['nodes'], cells,
                   comps+[n+j for j in range(n)])
    resp, wbar = av[:, :G+C], av[:, G+C:]
    src_n = np.empty((G, mesh.n_cells), dtype=complex)
    src_c = np.empty((C, mesh.n_cells), dtype=complex)
    source_inlet = np.asarray(sol['source_inlet'], dtype=complex)
    for i, (xa, dx) in enumerate(cells):
        xm = xa+0.5*dx
        pr = next(q for x0, x1, q in reg if x0 <= xm <= x1)
        bw = _propagating_block(pr, precursors, betas, *amps,
                                extra_c=extra_c)@wbar[i]
        for g in range(G):
            src_n[g, i] = -bw[2*g+1]
        for f in range(C):
            src_c[f, i] = bw[2*G+f]*pr['u']
    pts = None if xs is None else _ms_points(sol['segs'], sol['mats'], sol['nodes'],
                                             xs)[:, comps]
    chk = solve(st['check_scale'], 2)
    idx = _sampled_cells(mesh)
    av2 = _ms_cells(reg, chk['segs'], chk['mats'], chk['rates'], chk['nodes'],
                    [cells[i] for i in idx], comps)
    a_set, b_set = resp[idx], av2
    if xs is not None:
        pts2 = _ms_points(chk['segs'], chk['mats'], chk['nodes'], xs)[:, comps]
        a_set, b_set = np.vstack([a_set, pts]), np.vstack([b_set, pts2])
    err = _NULL_EST_FACTOR*_component_discrepancy(a_set, b_set)
    if not err <= _NULL_TOL:
        raise ValueError(
            f'the propagating-forcing response at omega = {omega:g} rad/s is '
            f'numerically undetermined: its estimated error {_estimate_text(err)} '
            '(each flux group and precursor family relative to its own maximum, '
            f'worst component; {_NULL_EST_FACTOR:g} x its difference from the '
            'same multiple-shooting solve with every segment halved) exceeds '
            f'{_NULL_TOL:.0e}'+_root_text(st['offset']))
    phi = resp[:, :G].T
    out = dict(phi=(phi[0] if G == 1 else phi), C=[resp[:, G+f] for f in range(C)],
               phi_x=None, C_x=None, source_n=src_n, source_c=[src_c[f] for f in range(C)],
               source_inlet=source_inlet,
               sigma_a=(float(st['sigma_vec'][0]) if G == 1 else st['sigma_vec']),
               k=k, error_estimate=float(err))
    if xs is not None:
        px = pts[:, :G].T
        out.update(phi_x=(px[0] if G == 1 else px), C_x=pts[:, G:].T)
    return out


def state_at_points(medium: dict, precursors: list[dict], length: float, coefficient,
                    x, *, omega: float = 0., regions=None) -> dict:
    """The source-free state (phi_g, J_g, C_i) at the points x in [0, L],
    propagated by single shooting (one matrix exponential per region from
    its left face) from y(0) = coefficient, the state at x = 0 (e.g. the
    normalized 'coefficient' of static_reference_cell_averages, with the
    medium's sigma_a set to the returned critical value); omega 0 for a
    steady state. Point values of a returned steady state
    (for a static figure). Returns {'phi': (G, nx)
    (1-D for one group), 'J': as phi, 'C': (C, nx)}, complex. Single
    shooting from x = 0 amplifies roundoff like exp(rate*x); point values of
    a multiple-shooting steady state (long or stiff multigroup slabs) come
    from static_reference_cell_averages(..., steady='multiple_shooting',
    x=...), not from this function."""
    p = _group_arrays(medium)
    G, C = p['G'], len(precursors)
    betas, chis = _precursor_arrays(precursors, G)
    check_precursors(precursors)
    reg = _region_tables(regions, length, G, medium)
    coef = np.asarray(coefficient, dtype=complex)
    if coef.shape != (2*G+C,) or not np.all(np.isfinite(coef)):
        raise ValueError(f'coefficient must be the finite state at x = 0, length {2*G+C}')
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    if xs.ndim != 1 or not np.all(np.isfinite(xs)) or np.any(xs < 0.) or np.any(xs > length):
        raise ValueError(f'x must be finite points in [0, {length:g}]')
    z0 = np.concatenate([coef, _affinite_state([])])
    out = np.array([_state_at(reg, float(xq), z0, precursors, omega, betas, chis, None, [])
                    for xq in xs])
    phi = out[:, [2*g for g in range(G)]].T
    J = out[:, [2*g+1 for g in range(G)]].T
    return dict(phi=(phi[0] if G == 1 else phi), J=(J[0] if G == 1 else J),
                C=out[:, 2*G:2*G+C].T)
