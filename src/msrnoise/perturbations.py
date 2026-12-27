"""Parameterized noise-source (forcing) generators.

Each generator assembles the first-order forcing of the linearized noise
equations for a prescribed cross-section perturbation, the parameter
derivative of the equilibrium residual b = -(dA/dp) dp x0, in the convention
of flowing.solve_coupled / solve_coupled_arrays (source_n on the neutron
rows, source_c on the conservative FV precursor rows) and, for the neutron
rows, of the expm/shooting references. The noise operators carry PROMPT-ONLY
fission on the neutron rows, born with the prompt fission spectrum
chi_prompt: group g receives chi_p,g sum_h (1 - beta_h) nu_sigma_f,h phi_h
(beta_h = sum_i beta_ih); the delayed part enters through the precursor
birth beta_ih*nu_sigma_f,h. Hence

    absorption delta_sigma_a,g:  b_n,g = -delta_sigma_a,g * phi0,g  (exact:
                                 sigma_a is absent from the precursor rows)
    fission    delta_nu_sf,h:    b_n,g = chi_p,g sum_h (1 - beta_h) delta_h phi0,h
                                 b_C,i = sum_h beta_ih delta_h phi0,h
                                 (fission_forcing)
    diffusion  delta_D:          b_g = +delta_D,g * phi0'',g  (see below)

chi_prompt follows the solvers' rule (flowing._chi_prompt_cells): (G,) or
(G, n), required for G >= 2, optional and exactly 1.0 for one group, where
the result is the in-group one bit for bit.

fission_source (v1) returns the TOTAL extra production delta*shape*phi0,h of
the perturbed group h, emitted with chi_prompt (b_n,g = chi_p,g *
delta*shape*phi0,h) on the neutron rows only, which is the exact forcing
only at beta = 0. Never combine its full-fission b_n with a precursor
source b_C: delayed production would be counted twice. Use fission_forcing.

For a diffusion (D) perturbation the linearized term is delta(D phi0'') =
delta_D*phi0'', which requires a second derivative of the basis state; no
diffusion generator is provided (use absorption or fission modes, whose
sources are exact for cell-average phi0).

Perturbation modes: temperature->density maps to an absorption
scaling (delta_sigma_a = -kappa_T*delta_T), void/bubble to a localized
absorption increase with a traveling profile, and coherent flow anomalies to
an advected pattern carried by the salt. A pattern frozen in the salt,
cos(k*(x - u*t)) = Re[exp(-i*k*x) exp(+i*omega*t)] with omega = k*u, has the
complex harmonic amplitude exp(-i*k*x) under exp(+i omega t): the advection
phase -k*x = -omega*x/u lives IN the source shape (advected_wave_shape returns
it), and a point downstream by dx lags by k*dx (cross-phase -k*dx). A real
cos(k*x) shape at the same omega is a standing wave, not an advected one.

Spatial shapes are per-cell factors scaled by the caller's amplitude: real
shapes in [0, 1]-normalized form, or complex unit-modulus shapes for
traveling patterns. Every source builder accepts both; a real shape gives
exactly the same source as before complex shapes were allowed.

Scope: fission_forcing and velocity_forcing have a precursor part. Their
b_C is the source on the conservative FV precursor row (T C = beta*nu_sf*phi
+ source_c), passed as flowing.solve_coupled(source_c=b_C); the ODE form C'
of the expm state carries b_C/u. flowing.steady_source_cell_averages takes
it in the same conservative convention (source_c, divided by u internally);
shooting.harmonic_source_cell_averages takes a neutron
source only. A perturbation carried by the fuel (dX exp(-i k x), k =
omega/u) has an exact reference that builds the continuous source itself:
flowing.propagating_reference_cell_averages (absorption, fission and
velocity amplitudes on the neutron and precursor rows; it also returns the
exact cell averages of that source for the FV solve). The return-boundary
forcing is the third value of velocity_forcing_fv, source_inlet (one term
per family, passed on as solve_coupled(source_inlet=...)): exactly 0 on the
default path, assembled for the opt-in velocity_form='conservative' and
loop_transit='modulated'. velocity_forcing returns the interior source only.

    velocity     delta_u:        b_C,i = -delta_u * shape * dC0_i/dx
                                 (velocity_forcing; ANE 90 Eqs. (21), (57))

with dC0_i/dx from the steady precursor balance u dC0_i/dx = sum_h beta_ih
nu_sigma_f,h phi0_h - lambda_i C0_i (exact for the exact cell averages of a
uniform cell, and equal to the upwind difference (C0_i,j - C0_i,j-1)/dx_j of
the FV steady state). This is the non-conservative form of the paper's
precursor equation (u dC/dx): the term -C0 d(delta_u)/dx of a conservative
linearization d(u C)/dx is absent, as in the paper; the loop transit time
is not modulated (the inlet condition C(0) = H(omega) C(L) is unchanged),
also as in the paper (ANE 90, Eqs. (17), (55)-(59)).

velocity_forcing_fv provides the opt-in variants of
both choices (velocity_form='conservative': the face fluxes
-d(delta_u C0)/dx require an inlet term q_in; loop_transit='modulated':
a loop term for the carried speed change, plus the inlet jump for the
conservative form only) and returns (b_n, b_C, source_inlet), all four combinations, with this
function reproduced bit for bit on its (advective, unmodulated) interior
source.
"""
from __future__ import annotations
import numpy as np
from .flowing import _chi_prompt_cells, _precursor_arrays, _loop_e, _velocity_options
from .mesh import Mesh1D
from .operators import check_precursors
from .transport import loop_transfer


def uniform_shape(mesh: Mesh1D) -> np.ndarray:
    return np.ones(mesh.n_cells)


def cosine_mode(mesh: Mesh1D, k: float, phase: float = 0.) -> np.ndarray:
    """cos(k*x + phase); k in rad/cm."""
    if not np.isfinite(k) or not np.isfinite(phase):
        raise ValueError('finite k and phase required')
    return np.cos(k*mesh.cell_centers+phase)


def gaussian_bump(mesh: Mesh1D, x0: float, width: float) -> np.ndarray:
    """Localized exp(-(x-x0)^2/(2 width^2)); the 'local component' shape."""
    if not np.isfinite(x0) or not np.isfinite(width) or width <= 0:
        raise ValueError('finite x0 and positive width required')
    return np.exp(-((mesh.cell_centers-x0)/width)**2/2.)


def advected_wave_shape(mesh: Mesh1D, k: float, u: float, omega: float) -> np.ndarray:
    """Complex harmonic amplitude exp(-i*k*x) (at cell centers) of the pattern
    cos(k*(x - u*t)) frozen in salt moving at speed u, under exp(+i omega t)
    with the advection consistency omega = k*u (checked here to 1e-9
    relative); a mismatched omega means the pattern and the flow disagree
    physically. Re[shape*exp(i*omega*t)] = cos(k*(x - u*t)); the shape's
    phase ratio between x+dx and x is exp(-i*k*dx)."""
    if not np.isfinite(k) or not np.isfinite(u) or not np.isfinite(omega):
        raise ValueError('finite k, u, omega required')
    if u <= 0 or k == 0:
        raise ValueError('advection requires positive u and nonzero k')
    if abs(omega-k*u) > 1e-9*max(abs(omega), abs(k*u)):
        raise ValueError('omega must equal k*u for a flow-advected pattern')
    return np.exp(-1j*k*mesh.cell_centers)


def _shape_array(shape, n: int) -> np.ndarray:
    """Per-cell shape factor: float for real input (unchanged behavior),
    complex for complex input (traveling patterns)."""
    s = np.asarray(shape)
    s = s.astype(complex if np.iscomplexobj(s) else float)
    if s.shape != (n,) or not np.all(np.isfinite(s)):
        raise ValueError('shape must be one finite value per cell')
    return s


def absorption_source(phi0: np.ndarray, shape: np.ndarray, delta: float,
                      group: int = 0) -> np.ndarray:
    """b_g = -delta*shape*phi0_g for the perturbed group; zero elsewhere.
    phi0: (n,) or (G, n); shape: one finite real or complex value per cell."""
    phi = np.asarray(phi0, dtype=complex)
    if phi.ndim == 1:
        phi = phi[None, :]
    G, n = phi.shape
    if not 0 <= group < G:
        raise ValueError('group index out of range')
    s = _shape_array(shape, n)
    if not np.isfinite(delta):
        raise ValueError('finite delta required')
    b = np.zeros((G, n), dtype=complex)
    b[group] = -delta*s*phi[group]
    return b


def _emit(chi_p: np.ndarray, production: np.ndarray) -> np.ndarray:
    """chi_p,g * production per cell, shape (G, n): the production (n,)
    born into the groups with the spectrum chi_p (G, n). The real and the
    imaginary part are scaled separately (real * real), so chi_p = 1 returns
    the production bit for bit (a float * complex product runs through a
    complex multiply, which can flip the sign of a zero part)."""
    out = np.empty(chi_p.shape, dtype=complex)
    out.real = chi_p*production.real
    out.imag = chi_p*production.imag
    return out


def fission_source(phi0: np.ndarray, shape: np.ndarray, delta: float,
                   group: int = 0, chi_prompt=None) -> np.ndarray:
    """v1: the TOTAL extra fission production delta*shape*phi0_h of
    nu_sigma_f,h -> nu_sigma_f,h + delta*shape in the perturbed group
    h = `group`, emitted with the prompt fission spectrum:
    b_g = chi_p,g * delta*shape*phi0_h. phi0: (n,) or (G, n); chi_prompt:
    (G,) or (G, n), required for G >= 2, optional (exactly 1.0) for one
    group (flowing._chi_prompt_cells).

    Exact only at beta = 0: the noise operators carry prompt-only fission on
    the neutron rows, so at finite beta this over-forces them by
    chi_p,g*sum_i beta_ih*delta*shape*phi0_h and omits the precursor birth.
    Never combine this full-fission b_n with a precursor source b_C (delayed
    production would be counted twice); use fission_forcing."""
    phi = np.asarray(phi0, dtype=complex)
    if phi.ndim == 1:
        phi = phi[None, :]
    G, n = phi.shape
    if not 0 <= group < G:
        raise ValueError('group index out of range')
    chi_p = _chi_prompt_cells(chi_prompt, G, n)
    total = absorption_source(phi0, shape, -delta, group)[group]
    return _emit(chi_p, total)


def fission_forcing(phi0: np.ndarray, shape: np.ndarray, delta,
                    precursors: list[dict], group: int | None = 0,
                    chi_prompt=None) -> tuple[np.ndarray, np.ndarray]:
    """Operator-consistent forcing (b_n, b_C) of the fission perturbation
    nu_sigma_f,h -> nu_sigma_f,h + delta_h*shape:

        b_n,g = chi_p,g * sum_h (1 - sum_i beta_ih) * delta_h * shape * phi0_h
        b_C,i = sum_h beta_ih * delta_h * shape * phi0_h

    with beta_ih read from `precursors` as the operator reads them (a scalar
    beta applies to every group; chi is required for multi-group, as in the
    solver) and chi_p the prompt fission spectrum chi_prompt ((G,) or
    (G, n); required for G >= 2, optional and exactly 1.0 for one group:
    flowing._chi_prompt_cells), the medium's, as the solver reads it. The
    extra prompt production of the perturbed group(s) is born in every group
    g with chi_p,g > 0 (b_n,g = 0 where chi_p,g = 0). phi0: (n,) or (G, n);
    shape: one finite real or complex factor per cell; delta: a scalar for
    one perturbed `group` (default 0, the fast group), or with group=None a
    scalar or one value per group.

    Returns b_n (G, n) and b_C (C, n), complex, to be passed together as
    flowing.solve_coupled(..., source_n=b_n, source_c=b_C) (or
    solve_coupled_arrays); b_C is the conservative precursor-row source, not
    divided by u."""
    phi = np.asarray(phi0, dtype=complex)
    if phi.ndim == 1:
        phi = phi[None, :]
    G, n = phi.shape
    s = _shape_array(shape, n)
    d = np.zeros(G)
    if group is None:
        d[:] = delta  # scalar or one value per group
    elif 0 <= group < G and np.ndim(delta) == 0:
        d[group] = delta
    else:
        raise ValueError('group index out of range, or a non-scalar delta for one group')
    if not np.all(np.isfinite(d)):
        raise ValueError('finite delta required')
    check_precursors(precursors)
    betas, _ = _precursor_arrays(precursors, G)  # (C, G)
    chi_p = _chi_prompt_cells(chi_prompt, G, n)  # (G, n)
    pert = d[:, None]*s*phi                      # delta_h*shape*phi0_h
    prompt = (1.0-betas.sum(axis=0))[:, None]*pert
    # sum over the fissioning groups h, accumulated row by row: one group
    # is that row bit for bit (a numpy sum over a length-1 axis adds +0.0
    # and can flip the sign of a zero)
    total = prompt[0]
    for h in range(1, G):
        total = total+prompt[h]
    return _emit(chi_p, total), betas@pert


def temperature_density_source(phi0: np.ndarray, shape: np.ndarray,
                               delta_T: float, kappa: float,
                               group: int = 0) -> np.ndarray:
    """Temperature->density chain, v1 linearization: a temperature rise dT
    lowers salt density, reducing the macroscopic absorption by
    delta_sigma_a = -kappa*dT (kappa > 0: expansion), so the noise source is
    +kappa*dT*shape*phi0_g (shape real or complex, as in absorption_source).
    kappa carries the fuel/salt thermodynamics; the temperature FEEDBACK loop
    (density->reactivity) is not closed here."""
    if not np.isfinite(delta_T) or not np.isfinite(kappa) or kappa < 0:
        raise ValueError('finite delta_T and nonnegative kappa required')
    return absorption_source(phi0, shape, -kappa*delta_T, group)


def velocity_forcing(phi0: np.ndarray, C0, shape: np.ndarray, delta_u: float,
                     precursors: list[dict], u: float,
                     nu_sigma_f) -> tuple[np.ndarray, np.ndarray]:
    """Forcing (b_n, b_C) of the fuel-velocity perturbation u -> u +
    delta_u*shape (ANE 90 Eqs. (21), (57)):

        b_n,g = 0,
        b_C,i = -delta_u * shape * dC0_i/dx,
        dC0_i/dx = (sum_h beta_ih nu_sigma_f,h phi0_h - lambda_i C0_i)/u,

    the steady precursor balance (exact for exact cell averages of phi0 and
    C0 over a uniform cell; at the FV steady state it is the upwind
    difference the FV block uses). The paper's non-conservative form
    (u dC/dx: no -C0 d(delta_u)/dx term) and an unmodulated loop transit
    time (see the module docstring). beta_ih from `precursors` as the
    operator reads them. phi0: (n,) or (G, n); C0: one per-cell array per
    family ((C, n) or a list); shape: one finite real or complex factor per
    cell (e.g. a propagating exp(-i k x), k = omega/u); delta_u: a finite
    real scalar (cm/s); u: the medium's positive speed (cm/s); nu_sigma_f: a
    scalar, one value per group, or (G, n) per cell.

    Returns b_n (G, n) (zero) and b_C (C, n), complex: the conservative
    precursor-row source for flowing.solve_coupled(source_n=b_n,
    source_c=b_C) or steady_source_cell_averages(source_c=b_C), not divided
    by u (the expm state equation carries b_C/u). The opt-in conservative
    form and a modulated loop transit time (and the matching inlet term
    q_in) are velocity_forcing_fv's."""
    phi = np.asarray(phi0, dtype=complex)
    if phi.ndim == 1:
        phi = phi[None, :]
    G, n = phi.shape
    s = _shape_array(shape, n)
    if not (np.isscalar(delta_u) and np.isreal(delta_u) and np.isfinite(delta_u)):
        raise ValueError('delta_u must be a finite real scalar')
    if not (np.isscalar(u) and np.isfinite(u) and u > 0):
        raise ValueError('u must be a positive finite scalar')
    check_precursors(precursors)
    betas, _ = _precursor_arrays(precursors, G)  # (C, G)
    C = len(precursors)
    c0 = np.asarray(C0, dtype=complex)
    if c0.shape != (C, n) or not np.all(np.isfinite(c0)):
        raise ValueError(f'C0 must be one finite per-cell array per family ({C}, {n})')
    nsf = np.asarray(nu_sigma_f, dtype=float)
    if nsf.ndim == 0:
        nsf = np.full((G, n), float(nsf))
    elif nsf.shape == (G,) and G != n:
        nsf = np.repeat(nsf[:, None], n, axis=1)
    elif nsf.shape != (G, n):
        raise ValueError(f'nu_sigma_f must be a scalar, one value per group or ({G}, {n})')
    if not np.all(np.isfinite(nsf)) or np.any(nsf < 0):
        raise ValueError('nu_sigma_f must be finite and nonnegative')
    lam = np.array([p['lambda'] for p in precursors], dtype=float)
    birth = betas@(nsf*phi)                      # (C, n): sum_h beta_ih nsf_h phi0_h
    dc0 = (birth-lam[:, None]*c0)/u
    return np.zeros((G, n), dtype=complex), -delta_u*s[None, :]*dc0


def velocity_forcing_fv(mesh: Mesh1D, phi0: np.ndarray, C0, delta_u: float,
                        precursors: list[dict], u: float, nu_sigma_f, *, k: float,
                        omega: float, loop_time_s: float | None,
                        return_fraction: float,
                        velocity_form: str = 'advective',
                        loop_transit: str = 'unmodulated') -> tuple:
    """Finite-volume forcing (b_n, b_C, source_inlet) of the fuel-velocity
    perturbation u -> u + delta_u exp(-i k x) exp(+i omega t) about the
    per-cell steady state (phi0, C0). The FV
    block is unchanged: every option is a source, the interior cell sources
    b_C (solve_coupled's source_c) plus one inlet term q_in per family,
    entering the solve as flowing.solve_coupled(source_n=b_n, source_c=b_C,
    source_inlet=q_in) (row 0 of family i gets (u/dx_0) q_in,i) or as
    steady_source_cell_averages(source_c=b_C, source_inlet=q_in).

    velocity_form: 'advective' (default; the interior source of
    velocity_forcing with the shape exp(-i k x_c) of the cell centres,
    bit for bit) or 'conservative' (-d(delta_u C0)/dx, the face fluxes
    G_f = du_f C0_(f-1) upwind, G_0 = du_0 C0_in, C0_in = H_i(0) C0_(n-1)).
    loop_transit: 'unmodulated' (default; q_in = 0 advective, the inlet jump
    conservative) or 'modulated' (du carried through the loop, du
    exp(-i k (L+t)): the loop term Lambda_i, plus the inlet jump for
    the conservative form only, again as q_in; requires loop_time_s not
    None). Refusals (ValueError): unknown option values, 'modulated'
    without a loop, a non-default option with delta_u = 0, a non-finite k
    or omega.

    phi0: (n,) or (G, n) per-cell steady flux; C0: one finite per-cell array
    per family ((C, n) or a list); delta_u a finite real scalar (cm/s); u
    the medium's positive speed; nu_sigma_f a scalar, one value per group,
    or (G, n) per cell (validation as velocity_forcing); k finite (rad/cm);
    omega finite (rad/s); loop_time_s / return_fraction as the solvers
    read them. Returns b_n ((G, n), zero: a velocity perturbation forces no
    neutron row), b_C ((C, n), complex, conservative row) and source_inlet
    ((C,) complex, exactly zero on the default path).

    q_in (the exact reference's source_inlet convention, with
    C0_i(L) := C0_i,(n-1) and C0_i(0) := C0_in):
        (advective, unmodulated): 0;
        (conservative, unmodulated):
            (1/u)[H_i(omega) du(L) C0_(n-1) - du(0) C0_in];
        (advective, modulated):
            r Lambda_i^A, Lambda_i^A = (du/u)(lambda_i/u)
              [exp(-i k L) C0_(n-1)] exp(-(lambda_i + i omega) tau_L)
              E(kappa);
        (conservative, modulated): r Lambda_i^P +
            (du/u)(exp(-i k (L+ell)) - 1) C0_in,
            Lambda_i^P = (du/u)(lambda_i/u + i k)
              [exp(-i k L) C0_(n-1)] exp(-(lambda_i + i omega) tau_L)
              E(kappa);
    with ell = u loop_time_s, kappa = omega/u - k, E(kappa) =
    expm1(i kappa ell)/(i kappa) and E exactly ell when kappa*ell = 0."""
    if not np.isfinite(omega):
        raise ValueError('omega must be finite')
    k = float(k)
    if not np.isfinite(k):
        raise ValueError('k must be finite (rad/cm)')
    cons, mod = _velocity_options(velocity_form, loop_transit, loop_time_s)
    if (cons or mod) and delta_u == 0.:
        raise ValueError("a non-default velocity option (velocity_form= "
                         "'conservative' or loop_transit='modulated') "
                         'requires a nonzero velocity amplitude (delta_u)')
    if mod:
        if not (np.isfinite(loop_time_s) and loop_time_s >= 0):
            raise ValueError('loop_time_s must be finite and nonnegative')
        if not (np.isfinite(return_fraction) and 0 <= return_fraction <= 1):
            raise ValueError('return_fraction must be finite and in [0, 1]')
    phi = np.asarray(phi0, dtype=complex)
    if phi.ndim == 1:
        phi = phi[None, :]
    G, n = phi.shape
    if n != mesh.n_cells:
        raise ValueError(f'phi0 must hold one value per cell ({mesh.n_cells})')
    b_n, b_C = velocity_forcing(phi0, C0, np.exp(-1j*k*mesh.cell_centers),
                                delta_u, precursors, u, nu_sigma_f)
    q_in = np.zeros(len(precursors), dtype=complex)
    if not (cons or mod):
        return b_n, b_C, q_in
    # The fluxes and the inlet terms. Faces f = 0..n at x_f
    # (left edges, then the outlet face); du_f = delta_u exp(-i k x_f).
    xfaces = np.concatenate([mesh.cell_centers-mesh.cell_widths/2,
                             [mesh.length]])
    du_f = delta_u*np.exp(-1j*k*xfaces)
    du_L, du_0 = du_f[n], du_f[0]
    # velocity_forcing has validated C0: one finite per-cell array per family
    c0 = np.asarray(C0, dtype=complex)
    C = len(precursors)
    dx = mesh.cell_widths
    L = xfaces[n]
    u_float = float(u)
    if cons:
        c_in = np.zeros(C, dtype=complex)
        if loop_time_s is not None:
            for i, pr in enumerate(precursors):
                # H_i(0) C0_i(L) (node 0 of the steady's own inlet condition)
                c_in[i] = float(np.real(loop_transfer(0., pr['lambda'],
                                    loop_time_s, return_fraction)))*c0[i, n-1]
        g_face = np.zeros((C, n+1), dtype=complex)
        g_face[:, 0] = du_0*c_in
        g_face[:, 1:] = c0*du_f[1:][None, :]
        b_C = -(g_face[:, 1:]-g_face[:, :-1])/dx[None, :]
    if mod or (cons and loop_time_s is not None):
        ell = u_float*loop_time_s if mod else 0.
        kappa = omega/u_float-k
        e_loop = _loop_e(kappa, ell)
        for i, pr in enumerate(precursors):
            last_i = np.exp(-1j*k*L)*c0[i, n-1]   # exp(-i k L) C0_i(L) = du(L) C0/delta_u
            dloop = np.exp(-(pr['lambda']+1j*omega)*loop_time_s)
            if mod:
                lam_tot = pr['lambda']/u_float + (1j*k if cons else 0.)
                q_in[i] = return_fraction*(delta_u/u_float)*lam_tot*last_i \
                    *dloop*e_loop
                if cons:
                    q_in[i] += (delta_u/u_float) \
                        *(np.exp(-1j*k*(L+ell))-1.)*c_in[i]
            elif cons:
                h_omega = loop_transfer(omega, pr['lambda'], loop_time_s,
                                        return_fraction)
                q_in[i] = (h_omega*du_L*c0[i, n-1]-du_0*c_in[i])/u_float
    return b_n, b_C, q_in
