"""Closed-form references for the published MSR neutron-noise benchmarks
(TASK-20261003-01; definitions in ``configs/benchmarks/*.yaml``, loaded by
:func:`msrnoise.config.load_benchmark`).

Independent of the solvers: nothing here imports ``flowing``, ``shooting``,
``mpact`` or ``analytical``. Equations are restated in msrnoise notation from
the sources below; the locators name the source equations (printed page =
PDF page for the lecture; ANE 90 journal pages; SSM report pages, PDF page =
report page + 6).

Sources
-------
* lecture8: I. Pazsit and V. Dykin, TMSR Education Lecture 8, "Kinetics,
  dynamics and noise analysis of the TMSR" (Chalmers, 2018), Eqs. (8.20)-(8.26)
  pp. 8-9, (8.77)-(8.87) pp. 24-25, Table 8.1 pp. 11-12;
* ane90: V. Dykin, I. Pazsit, R. Sanchez, Ann. Nucl. Energy 90 (2016) 93-105,
  Eqs. (6)-(9) p. 94, Table 1 p. 98;
* ssm2013_04: I. Pazsit, H. N. Tran, V. Dykin, A. Jonsson, SSM Report 2013:04,
  ch. 2, Eqs. (24)-(40), report pp. 27-30, Table 9 p. 31;
* ane38 (S021): A. Jonsson, I. Pazsit, Ann. Nucl. Energy 38 (2011) 1238-1251,
  Section 3 (infinite fuel speed), Eqs. (12)-(19) pp. 1240-1241, (21)-(41)
  pp. 1243-1246, Table 1 p. 1240 (journal pages; TASK-20261003-01 P4c);
* iet_book (TASK-20261012-01): the repository I. Pazsit, *IET_book* (companion
  files of the book below), https://github.com/imre-chalmers-se/IET_book,
  commit 4c73e8281f5e2917e8ad6767561d111fe545391c, file
  ``twogroup_unified.nb`` (git blob c2b6ed20fd3f91a401c745d1f9278b2b60d15027),
  cells In[3], In[18] (data and spectra), In[28] (static terms, material
  buckling, k_inf), In[75]-In[76] (the 3-D -> 1-D collapse), In[86] (the
  dynamic cross sections), In[92], In[95], In[97], In[98], In[102] (roots,
  kernels, coefficients, Green's matrix); and the book I. Pazsit, H.-N. Tran,
  Z. Elter (eds.), *Surveillance and Diagnostics of Next Generation Nuclear
  Reactors*, The Institution of Engineering and Technology (IET), 2025, ISBN
  9781839537080 (print), 9781839537097 (electronic), doi:10.1049/PBPO233E,
  read since 2026-10-16 in the owner's copy (lit:in/PBPO233E.pdf, sha256
  b9d80501c8319128b82ca4507ca991eef9ad8e5fbf21bef96ae4b81ab69fad9b; printed
  page = PDF page - 25): its Chs. 3-4 (pp. 107-173) come from the book's own
  notebook, which reads the repository's data/active (pp. 109, 263-265), with
  the theory in Ch. 2 (pp. 7-106); the alpha rules of the propagation adjoints
  (pp. 37, 65-66, 133, 156-157, 170-171) are restated below (card P5a). The
  repository has no LICENSE; used with the author's permission, relayed by the
  owner (2026-10-12).

Conventions
-----------
* Harmonic convention exp(+i omega t) on both sides (lecture Eq. (69) p. 23
  carries -i omega/v), so phases compare directly (mod 2 pi).
* One group, bare slab of extrapolated width H = 2a, zero flux at the
  extrapolated faces. The B1/B2 functions take the lecture's centred
  coordinate x in [-a, a] (x_msr = x + a); the B5 functions take SSM's
  z in [0, H] (= x_msr); the IET functions take the notebook's centred x in
  [-a, a] and the half-width a.
* Green's-function normalization, ``form`` (keyword-only, no default):

  - ``'grad2'``: the lecture's form, the equation with a bare Laplacian,
    G'' + B^2(omega) G [+ (eta(omega)/T) int G dx'] = delta(x - x0)
    (Eqs. (8.80), (8.85)); for two groups each group row divided by its
    D_g, i.e. G_grad2[i, j] = G_D[i, j] D_j;
  - ``'D'``: the equation multiplied by D, D G'' + ... = delta(x - x0), so
    G_D = G_grad2 / D (one group); SSM's native form, Eq. (30)
    (operator D_g d^2/dz^2 - Sigma_g(omega)).

  The noise of a physical neutron source density Q (the term + Q in
  (1/v) d phi/dt = D phi'' + ... + Q) is delta phi = -int G_D Q dx': the
  msrnoise response to a unit point source density at x0 is -G_D (equal
  magnitude, phase offset pi; one group: -G_grad2 / D). An absorption
  perturbation is the source Q = -delta Sigma_a phi0, so delta phi =
  int G_D delta Sigma_a phi0 dx' (lecture Eq. (8.77): the D-form operator
  applied to delta phi equals delta Sigma_a phi0).
* Prompt fission (B5): every fission neutron is born fast (chi = chi_prompt =
  (1, 0)); the precursors are eliminated, nu_sigma_f,g(omega) =
  nu_sigma_f,g (1 - beta i omega/(lambda + i omega)) (SSM p. 28).
* Prompt and delayed spectra (IET): fission neutrons born in group g with
  chi_g(omega) = (1 - beta) chi_p,g + beta lambda/(lambda + i omega) chi_d,g
  (one precursor family, eliminated; notebook In[86]). With chi_p = chi_d =
  (1, 0) this is B5's model.

Contents
--------
* B1 (u = 0): :func:`b1_green`, :func:`b1_buckling2`;
* B2 (u = infinity): :func:`b2_green`, :func:`b2_K`, :func:`b2_buckling2`,
  :func:`b2_eta`, the criticality (8.25) :func:`b2_criticality_residual`,
  :func:`b2_critical_nu_sigma_f` (Sigma_a fixed) and
  :func:`b2_critical_sigma_a` (nu_sigma_f fixed); the static state (8.21),
  (8.26) :func:`b2_static_state`;
* B3/B4 (finite u) static criticality by an in-module 3 x 3 expm
  characteristic solve: :func:`msr_static_det`, :func:`msr_critical_nu_sigma_f`;
* B5 (two groups): :func:`b5_green_matrix`, :func:`b5_roots`,
  :func:`b5_cross_sections`, :func:`b5_static_fluxes`, :func:`b5_k`;
* S021 (two groups, u = infinity; TASK-20261003-01 P4c): the roots
  :func:`s021_roots`, the criticality (the derived Eq. (19) and, for the
  record, the printed one) :func:`s021_criticality_residual`,
  :func:`s021_critical_nu_sigma_f`, the static state (Eq. (14) with A = 1)
  :func:`s021_static_state` and the Green's matrix (Eqs. (23)-(41), the
  derived Eq. (41)) :func:`s021_green_matrix`; centred x in [-a, a], D form;
* IET book (two groups, u = 0, prompt and delayed spectra per group;
  TASK-20261012-01): the Green's matrix :func:`iet_green_matrix`, the roots
  :func:`iet_roots`, the cross sections :func:`iet_cross_sections`, the 3-D ->
  1-D collapse :func:`iet_collapse` and the diagnostic :func:`iet_kinf`;
  centred x in [-a, a], D form as in the notebook; from the book (P5a), the
  material buckling and critical half-width :func:`iet_material_buckling`,
  :func:`iet_critical_half_width`, the static flux ratio :func:`iet_static_c_mu`,
  the alpha rules :func:`iet_alpha` and the propagation adjoints :func:`iet_psi`;
* IET handbook, finite u, two groups (TASK-20261018-01): the finite-velocity
  two-group Green's matrix :func:`msr_two_group_finite_u` (moving fuel, one
  precursor family, fast fission; u = 0 delegates to :func:`iet_green_matrix`;
  u > 0 by multiple shooting with a refine-2 determinacy estimate, refused above
  FU_NULL_TOL, F1); centred x in [-a, a], D form; aliases
  :func:`msr_two_group_finite_u_green_matrix` and
  :func:`msr_fast_two_group_green_matrix`;
* Table 8.1 rules: :func:`lecture_traditional_nu_sigma_f`,
  :func:`lecture_beta_over_Lambda_v`;
* rule T-C (the card's anchor rule for digitized figure points):
  :func:`tc_allowance`, :func:`tc_check`; the reproduction verdict
  :func:`figure_verdict`; closed-form figures of a loaded definition:
  :func:`figure_model`, :func:`evaluate_figure`; the tracked
  stroke maxima of a figure's per_curve_maximum interpretations (reading
  rule J6): :func:`curve_maximum`, :func:`visible_x`,
  :func:`per_curve_maximum_scale`;
* phases and recirculation ripples (TASK-20261003-01 P3): :func:`wrap_phase`,
  :func:`phase_deviation`, :func:`tc_check_phase` (rule T-C mod 2 pi),
  :func:`recirculation_frequency`;
* box and cell averages of a Green's function (the exact solution of a
  one-cell box source of uniform density, averaged over the cells,
  TASK-20261003-01 P2): :func:`box_cell_average`. It is not the
  counterpart of the finite-volume one-cell box: that box is the 3-point
  point source at the cell's centre (rule K1), whose counterpart is the
  point-source Green's function at the cell centres (see the function).
"""
from __future__ import annotations

import math

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq

GREEN_FORMS = ('grad2', 'D')

# rule T-C (TASK-20261003-01, preregistered on the card)
TC_SIGMA_FACTOR = 3.0
TC_LINEAR_REL = 0.03          # linear axes: max(3 sigma, 0.03 |anchor|)
TC_LOG_DECADES = 0.013        # log axes: max(3 sigma_log10, 0.013) in log10 units
TC_POSITION_REL = 0.02        # peak / ripple positions: max(3 sigma, 0.02 |anchor|)

_SERIES_W = 0.05              # |w| below which the series branches are used
_SCAN_POINTS = 400            # criticality scans: cells between the bounds


# --------------------------------------------------------------- helpers

def _finite_positive(**kw) -> None:
    for k, x in kw.items():
        if not (np.isscalar(x) and np.isfinite(x) and x > 0):
            raise ValueError(f'{k} must be a finite positive scalar (got {x!r})')


def _finite_nonnegative(**kw) -> None:
    for k, x in kw.items():
        if not (np.isscalar(x) and np.isfinite(x) and x >= 0):
            raise ValueError(f'{k} must be a finite nonnegative scalar (got {x!r})')


def _check_beta(beta) -> None:
    if not (np.isscalar(beta) and np.isfinite(beta) and 0 <= beta < 1):
        raise ValueError(f'beta must be a finite scalar in [0, 1) (got {beta!r})')


def _check_form(form) -> None:
    if form not in GREEN_FORMS:
        raise ValueError(f'form must be one of {GREEN_FORMS} (the Green\'s-function '
                         f'normalization, explicit; got {form!r})')


def _omega(omega) -> np.ndarray:
    w = np.asarray(omega, dtype=float)
    if np.any(~np.isfinite(w)):
        raise ValueError('omega must be finite (real, rad/s)')
    return w


def _positions(x, lo: float, hi: float, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(x)) or np.any(x < lo) or np.any(x > hi):
        raise ValueError(f'{name} must lie in [{lo}, {hi}]')
    return x


def _right_half(k: np.ndarray) -> np.ndarray:
    """k or -k, whichever has Re >= 0 (the functions using it are even in k)."""
    return np.where(k.real < 0, -k, k)


def _sinh_ratio(k, zlo, zhi, H) -> np.ndarray:
    """h(k) = sinh(k zlo) sinh(k (H - zhi)) / (k sinh(k H)) for 0 <= zlo <=
    zhi <= H, even in k; overflow- and cancellation-free (exponential form
    with expm1 on Re k >= 0; the k -> 0 limit zlo (H - zhi)/H at k = 0).
    The Dirichlet Green's functions: (d^2/dz^2 - k^2) h = -delta(z - z0) with
    h = 0 at z = 0, H (zlo = min(z, z0), zhi = max(z, z0))."""
    k = _right_half(np.asarray(k, dtype=complex))
    zlo = np.asarray(zlo, dtype=float)
    zhi = np.asarray(zhi, dtype=float)
    k, zlo, zhi = np.broadcast_arrays(k, zlo, zhi)
    out = np.empty(k.shape, dtype=complex)
    zero = k == 0
    out[zero] = zlo[zero] * (H - zhi[zero]) / H
    kk, lo, hi = k[~zero], zlo[~zero], zhi[~zero]
    with np.errstate(over='ignore', invalid='ignore'):
        out[~zero] = (np.exp(-kk * (hi - lo)) * np.expm1(-2 * kk * lo)
                      * np.expm1(-2 * kk * (H - hi)) / (-2 * kk * np.expm1(-2 * kk * H)))
    return out


def lecture_beta_over_Lambda_v(beta: float, nu_sigma_f: float,
                               beta_over_Lambda: float = 100.0) -> float:
    """Lecture Table 8.1 (pp. 11-12) neutron speed v = 100/(beta nu_sigma_f):
    beta/Lambda = 100 /s with Lambda = 1/(v nu_sigma_f) (p. 11, section 8.3.7)."""
    _finite_positive(beta=beta, nu_sigma_f=nu_sigma_f, beta_over_Lambda=beta_over_Lambda)
    return beta_over_Lambda / (beta * nu_sigma_f)


def lecture_traditional_nu_sigma_f(*, H: float, D: float, sigma_a: float) -> float:
    """Lecture Table 8.1: nu_sigma_f = Sigma_a + D (pi/H)^2, the critical
    static-fuel (u = 0) bare slab of extrapolated width H."""
    _finite_positive(H=H, D=D)
    _finite_nonnegative(sigma_a=sigma_a)
    return sigma_a + D * (math.pi / H) ** 2


# --------------------------------------------------------------- B1 (u = 0)

def b1_buckling2(omega, *, D: float, sigma_a: float, nu_sigma_f: float, beta: float,
                 lam: float, v: float) -> np.ndarray:
    """B^2(omega) of the static-fuel one-group noise equation with the
    precursors eliminated (lecture Eqs. (8.86)-(8.87), p. 25, in material
    form): D B^2 = nu_sigma_f - Sigma_a - i omega/v
    - i omega beta nu_sigma_f/(lambda + i omega). With the critical
    nu_sigma_f = Sigma_a + D (pi/H)^2 this equals (8.86):
    (pi/H)^2 [1 - 1/((1 - Sigma_a/nu_sigma_f) G0(omega))],
    G0 = 1/(i omega (Lambda + beta/(i omega + lambda))), Lambda = 1/(v nu_sigma_f)
    (the printed "B0^2 = pi/H" reads (pi/H)^2)."""
    _finite_positive(D=D, lam=lam, v=v)
    _finite_nonnegative(sigma_a=sigma_a, nu_sigma_f=nu_sigma_f)
    _check_beta(beta)
    s = 1j * _omega(omega)
    return (nu_sigma_f - sigma_a - s / v - s * beta * nu_sigma_f / (lam + s)) / D


def b1_green(x, x0, omega, *, H: float, D: float, sigma_a: float, nu_sigma_f: float,
             beta: float, lam: float, v: float, form: str) -> np.ndarray:
    """B1: Green's function of the static-fuel (u = 0) bare slab, one group,
    one delayed group, zero flux at x = +-a (lecture Eq. (8.85), p. 25):
        G(x, x0) = -sin B(a + x<) sin B(a - x>) / (B sin 2Ba),
    x< = min(x, x0), x> = max(x, x0), B = B(omega) of :func:`b1_buckling2`;
    G'' + B^2 G = delta(x - x0) for ``form='grad2'``, G/D for ``form='D'``.
    x, x0: centred coordinates in [-H/2, H/2]; x, x0 and omega broadcast."""
    _check_form(form)
    _finite_positive(H=H)
    a = H / 2
    x = _positions(x, -a, a, 'x')
    x0 = _positions(x0, -a, a, 'x0')
    B2 = b1_buckling2(omega, D=D, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f, beta=beta,
                      lam=lam, v=v)
    B2, x, x0 = np.broadcast_arrays(B2, x, x0)
    zlo = np.minimum(x, x0) + a
    zhi = np.maximum(x, x0) + a
    # sin(B zlo) sin(B (H - zhi)) / (B sin BH) = h(iB)
    G = -_sinh_ratio(1j * np.sqrt(B2.astype(complex)), zlo, zhi, H)
    return G if form == 'grad2' else G / D


# --------------------------------------------------------------- B2 (u = infinity)

def b2_buckling2(omega, *, D: float, sigma_a: float, nu_sigma_f: float, beta: float,
                 v: float) -> np.ndarray:
    """Lecture Eq. (8.78), p. 24: B^2(omega) = B0^2 - i omega/(v D),
    B0^2 = ((1 - beta) nu_sigma_f - Sigma_a)/D (Eq. (8.22), p. 8)."""
    _finite_positive(D=D, v=v)
    _finite_nonnegative(sigma_a=sigma_a, nu_sigma_f=nu_sigma_f)
    _check_beta(beta)
    return ((1 - beta) * nu_sigma_f - sigma_a - 1j * _omega(omega) / v) / D


def b2_eta(omega, *, D: float, nu_sigma_f: float, beta: float, lam: float) -> np.ndarray:
    """Lecture Eq. (8.79), p. 24: eta(omega) = lambda eta0/(lambda + i omega),
    eta0 = nu_sigma_f beta/D (Eq. (8.24))."""
    _finite_positive(D=D, lam=lam)
    _finite_nonnegative(nu_sigma_f=nu_sigma_f)
    _check_beta(beta)
    return lam * nu_sigma_f * beta / D / (lam + 1j * _omega(omega))


def b2_K(omega, *, H: float, L: float, D: float, sigma_a: float, nu_sigma_f: float,
         beta: float, lam: float, v: float) -> np.ndarray:
    """Lecture Eq. (8.83), p. 24:
        K(omega) = B^2 cos Ba + (2 a eta/T) cos Ba - (2 eta/(T B)) sin Ba,
    T = L + H the total recirculation length (p. 8). K(0) = 0 is the
    criticality equation (8.25) (p. 9). Direct complex trigonometry
    (moderate |B| a only; :func:`b2_green` uses a scaled stable form)."""
    _finite_positive(H=H, lam=lam)
    _finite_nonnegative(L=L)
    a, T = H / 2, L + H
    B2 = b2_buckling2(omega, D=D, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f, beta=beta, v=v)
    eta = b2_eta(omega, D=D, nu_sigma_f=nu_sigma_f, beta=beta, lam=lam)
    B = np.sqrt(B2.astype(complex))
    with np.errstate(invalid='ignore', divide='ignore'):
        sinc = np.where(B == 0, a, np.sin(B * a) / np.where(B == 0, 1, B))
    return B2 * np.cos(B * a) + 2 * eta / T * (a * np.cos(B * a) - sinc)


def _one_minus_tanh_ratio(w: np.ndarray) -> np.ndarray:
    """1 - tanh(w)/w for Re w >= 0, cancellation-free (series for |w| < 0.05)."""
    w = np.asarray(w, dtype=complex)
    out = np.empty_like(w)
    small = np.abs(w) < _SERIES_W
    w2 = w[small] ** 2
    out[small] = w2 * (1 / 3 + w2 * (-2 / 15 + w2 * (17 / 315 + w2 * (-62 / 2835
                                                                    + w2 * 1382 / 155925))))
    wb = w[~small]
    q = np.exp(-2 * wb)
    out[~small] = 1 - (-np.expm1(-2 * wb)) / (1 + q) / wb
    return out


def b2_criticality_residual(nu_sigma_f: float, *, H: float, L: float, D: float,
                            sigma_a: float, beta: float, lam: float) -> float:
    """The criticality equation (8.25) (lecture p. 9) divided by B0^2 (its
    trivial root B0 = 0, phi0 = 0, removed):
        F = cos w + (2 eta0 a^3/T) (cos w - sin w / w)/w^2,  w = B0 a,
    real for real B0^2 of either sign (even in w), F > 0 subcritical."""
    _finite_positive(H=H, D=D, lam=lam)
    _finite_nonnegative(L=L, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f)
    _check_beta(beta)
    a, T = H / 2, L + H
    eta0 = nu_sigma_f * beta / D
    s = ((1 - beta) * nu_sigma_f - sigma_a) / D
    w = complex(np.sqrt(complex(s))) * a
    if abs(w) < _SERIES_W:
        w2 = w * w
        r = -1 / 3 + w2 * (1 / 30 + w2 * (-1 / 840 + w2 * (1 / 45360 - w2 / 3991680)))
    else:
        r = (np.cos(w) - np.sin(w) / w) / (w * w)
    return float((np.cos(w) + 2 * eta0 * a ** 3 / T * r).real)


def b2_critical_nu_sigma_f(*, H: float, L: float, D: float, sigma_a: float, beta: float,
                           lam: float) -> float:
    """B2: the fundamental root of the criticality equation (8.25) (lecture
    p. 9) for nu_sigma_f at fixed Sigma_a (p. 9: with equal absorption the
    MSR needs the larger fission cross section). The scan runs upward from
    nu_sigma_f = Sigma_a (subcritical: F > 0 there is required) to the
    prompt-critical bound (Sigma_a + D (pi/(2a))^2)/(1 - beta), where
    F = -2 eta0 a^3 sin(w)/(T w^3) < 0; the first sign change is bisected
    (brentq, xtol 1e-18). The fundamental is the smallest such root, with
    0 < B0 a < pi or B0^2 <= 0 (a single-signed flux
    phi0 = A (cos B0 x - cos B0 a), Eq. (8.21))."""
    _finite_positive(H=H, D=D, lam=lam, sigma_a=sigma_a)
    _finite_nonnegative(L=L)
    _check_beta(beta)
    if beta == 0:
        raise ValueError('beta = 0: no delayed neutrons, the criticality is the static one')
    a = H / 2
    kw = dict(H=H, L=L, D=D, sigma_a=sigma_a, beta=beta, lam=lam)
    lo = sigma_a
    hi = (sigma_a + D * (math.pi / (2 * a)) ** 2) / (1 - beta)
    grid = np.linspace(lo, hi, _SCAN_POINTS + 1)
    F = np.array([b2_criticality_residual(n, **kw) for n in grid])
    if not F[0] > 0:
        raise ValueError(f'(8.25) residual {F[0]:.3e} <= 0 at nu_sigma_f = Sigma_a: no '
                         'subcritical start for the scan')
    idx = np.nonzero((F[:-1] > 0) & (F[1:] <= 0))[0]
    if idx.size == 0:
        raise ValueError('no sign change of (8.25) below the prompt-critical bound')
    i = int(idx[0])
    if F[i + 1] == 0:
        root = float(grid[i + 1])
    else:
        root = brentq(lambda n: b2_criticality_residual(n, **kw), grid[i], grid[i + 1],
                      xtol=1e-18, rtol=4 * np.finfo(float).eps, maxiter=200)
    s = ((1 - beta) * root - sigma_a) / D
    if s > 0 and math.sqrt(s) * a >= math.pi:
        raise ValueError('the root found is not the fundamental (B0 a >= pi)')
    return float(root)


def b2_critical_sigma_a(*, H: float, L: float, D: float, nu_sigma_f: float, beta: float,
                        lam: float) -> float:
    """The (8.25) root for Sigma_a at fixed nu_sigma_f (the alternative
    criticality rule; a nuisance setting of the lecture's Fig. 8.12). The
    scan runs downward from Sigma_a = nu_sigma_f (subcritical) to the
    prompt-critical Sigma_a = (1 - beta) nu_sigma_f - D (pi/H)^2 and the
    first sign change is bisected; the fundamental is the largest such
    Sigma_a, with 0 < B0 a < pi or B0^2 <= 0."""
    _finite_positive(H=H, D=D, lam=lam, nu_sigma_f=nu_sigma_f)
    _finite_nonnegative(L=L)
    _check_beta(beta)
    a = H / 2

    def F(sa):
        return b2_criticality_residual(nu_sigma_f, H=H, L=L, D=D, sigma_a=sa, beta=beta, lam=lam)
    hi = nu_sigma_f
    lo = max((1 - beta) * nu_sigma_f - D * (math.pi / (2 * a)) ** 2, 0.0)
    grid = np.linspace(hi, lo, _SCAN_POINTS + 1)
    vals = np.array([F(s) for s in grid])
    if not vals[0] > 0:
        raise ValueError('(8.25) residual <= 0 at Sigma_a = nu_sigma_f: no subcritical start')
    idx = np.nonzero((vals[:-1] > 0) & (vals[1:] <= 0))[0]
    if idx.size == 0:
        raise ValueError('no sign change of (8.25) above the prompt-critical Sigma_a')
    i = int(idx[0])
    root = float(grid[i + 1]) if vals[i + 1] == 0 else brentq(
        F, grid[i + 1], grid[i], xtol=1e-18, rtol=4 * np.finfo(float).eps, maxiter=200)
    s = ((1 - beta) * nu_sigma_f - root) / D
    if s > 0 and math.sqrt(s) * a >= math.pi:
        raise ValueError('the root found is not the fundamental (B0 a >= pi)')
    return float(root)


def b2_green(x, x0, omega, *, H: float, L: float, D: float, sigma_a: float,
             nu_sigma_f: float, beta: float, lam: float, v: float, form: str) -> np.ndarray:
    """B2: Green's function of the one-group MSR slab at infinite fuel speed
    (lecture Eqs. (8.80)-(8.83), p. 24):
        G'' + B^2(omega) G + (eta(omega)/T) int_{-a}^{a} G(x', x0) dx' = delta(x - x0),
        G = -eta phi(x) phi(x0) / (T K B^2 cos Ba) + G_t(x, x0),
    phi(x) = cos Bx - cos Ba (8.82), K of (8.83), G_t the static-fuel form
    -sin B(a + x<) sin B(a - x>)/(B sin 2Ba) with this B(omega) (8.81);
    T = L + H. ``form='grad2'`` as printed, ``form='D'`` divided by D.
    Evaluated in the scaled form (k = i B, Re k >= 0, everything divided by
    cosh^2(ka)): phi/cos Ba = -expm1(-k(a + x)) expm1(-k(a - x))/(1 + e^{-2ka}),
    K/cos Ba = B^2 + (2 a eta/T)(1 - tanh(ka)/(ka)). x, x0 centred in
    [-H/2, H/2]; broadcast with omega."""
    _check_form(form)
    _finite_positive(H=H)
    _finite_nonnegative(L=L)
    a, T = H / 2, L + H
    x = _positions(x, -a, a, 'x')
    x0 = _positions(x0, -a, a, 'x0')
    B2 = b2_buckling2(omega, D=D, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f, beta=beta, v=v)
    eta = b2_eta(omega, D=D, nu_sigma_f=nu_sigma_f, beta=beta, lam=lam)
    B2, eta, x, x0 = np.broadcast_arrays(B2, eta, x, x0)
    k = _right_half(1j * np.sqrt(B2.astype(complex)))
    Gt = -_sinh_ratio(k, np.minimum(x, x0) + a, np.maximum(x, x0) + a, H)
    q = np.exp(-2 * k * a)

    def p(y):                     # phi(y)/cos(Ba)
        return -np.expm1(-k * (a + y)) * np.expm1(-k * (a - y)) / (1 + q)
    K_hat = B2 + 2 * a * eta / T * _one_minus_tanh_ratio(k * a)
    G = Gt - eta * p(x) * p(x0) / (T * B2 * K_hat)
    return G if form == 'grad2' else G / D


def b2_static_state(x, *, H: float, L: float, D: float, sigma_a: float, nu_sigma_f: float,
                    beta: float, lam: float) -> tuple[np.ndarray, float]:
    """B2 static state at infinite fuel speed (lecture Eqs. (8.21)-(8.22),
    (8.26), pp. 8-9): phi0(x) = A (cos B0 x - cos B0 a), B0^2 = ((1 - beta)
    nu_sigma_f - Sigma_a)/D (cosh for B0^2 < 0), and the uniform precursor
    density C0 = beta nu_sigma_f/(lambda T) int_{-a}^{a} phi0 dx, T = L + H;
    A normalizes int_{-a}^{a} phi0 dx = 1, so C0 = beta nu_sigma_f/(lambda T).
    Pass the critical nu_sigma_f (:func:`b2_critical_nu_sigma_f`): the shape
    solves (8.20) only there. x centred in [-H/2, H/2]. Returns (phi0, C0)."""
    _finite_positive(H=H, D=D, lam=lam)
    _finite_nonnegative(L=L, sigma_a=sigma_a, nu_sigma_f=nu_sigma_f)
    _check_beta(beta)
    a, T = H / 2, L + H
    x = _positions(x, -a, a, 'x')
    b2 = ((1 - beta) * nu_sigma_f - sigma_a) / D
    if b2 > 0:
        B = math.sqrt(b2)
        shape = np.cos(B * x) - math.cos(B * a)
        integral = 2 * math.sin(B * a) / B - 2 * a * math.cos(B * a)
    elif b2 < 0:
        B = math.sqrt(-b2)
        shape = np.cosh(B * x) - math.cosh(B * a)
        integral = 2 * math.sinh(B * a) / B - 2 * a * math.cosh(B * a)
    else:
        shape = (a * a - x * x) / 2
        integral = 2 * a ** 3 / 3
    return shape / integral, beta * nu_sigma_f / (lam * T)


def no_recirculation_uinf_nu_sigma_f(*, H: float, D: float, sigma_a: float,
                                     beta: float) -> float:
    """Critical nu_sigma_f at fixed Sigma_a of the one-group slab with no precursor
    recirculation (open inlet C0(0) = 0, ANE 50:206 Eq. (55), p. 210) in the limit
    u -> infinity: every precursor leaves the core before it decays (C0 -> 0), so
    the slab is prompt critical, (1 - beta) nu_sigma_f - Sigma_a = D (pi/H)^2 (the
    u -> infinity limit of Eq. (22), p. 208; TASK-20261003-01 P4a)."""
    _finite_positive(H=H, D=D)
    _finite_nonnegative(sigma_a=sigma_a)
    _check_beta(beta)
    return (sigma_a + D * (math.pi / H) ** 2) / (1 - beta)


def no_recirculation_uinf_state(x, *, H: float) -> tuple[np.ndarray, float]:
    """Static state of that prompt-critical slab (no recirculation, u -> infinity;
    :func:`no_recirculation_uinf_nu_sigma_f`): phi0(x) = (pi/(2H)) cos(pi x/H),
    normalized to int_{-a}^{a} phi0 dx = 1, and C0 = 0 (ANE 50:206 p. 212: the
    precursor distribution for infinite velocity without recirculation is exactly
    zero). x centred in [-H/2, H/2]. Returns (phi0, C0)."""
    _finite_positive(H=H)
    a = H / 2
    x = _positions(x, -a, a, 'x')
    return (math.pi / (2 * H)) * np.cos(math.pi * x / H), 0.0


# ------------------------------------------- box and cell averages (of a box source)

_GL_NODES = 16


def box_cell_average(kernel, edges, box, n_gauss: int = _GL_NODES) -> np.ndarray:
    """Averages of a Green's function kernel(x, x0) over a source box x0 in
    [box[0], box[1]] and over each cell x in [edges[i], edges[i+1]]:
        (1/(w_box dx_i)) int_box int_cell kernel(x, x0) dx dx0,
    the exact solution of a source of uniform density 1/w_box over the box
    (unit strength), averaged over each cell. This is NOT the exact
    counterpart of the finite-volume one-cell box source
    (msrnoise.flowing.box_source): with the 3-point leakage that box is the
    point source at the cell's centre x_c (rule K1, TASK-20261003-01 P2),
    so the FV solution converges at second order, in every cell including
    the source cell, to the point-source Green's function G(x_i, x_c) at
    the cell centres (the owner's 2026-10-06 redefinition of the P2 gates
    G3 and G6b compares with that). In the source cell this average is
    G(x_c, x_c) + E|x - x0|/(2D) = G(x_c, x_c) + dx/(6D) (one group, D form,
    [D G'] = +1, the box equal to the cell), a first-order difference;
    elsewhere the two agree to second order. kernel(x, x0) broadcasts
    over equally shaped arrays and may add trailing dimensions (e.g. B5's
    (2, 2)); it is smooth on either side of x = x0 (the kink of a Green's
    function). Gauss-Legendre with n_gauss
    nodes: the x0 integral over the box is split at the cell edges inside
    it, and each cell's x integral at x0 when x0 lies in that cell (two
    pieces, one of them empty otherwise), so every piece is smooth.
    Returns an array (n_cells, ...)."""
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0) \
            or not np.all(np.isfinite(edges)):
        raise ValueError('edges must be a finite increasing 1-D array of cell edges')
    b0, b1 = (float(v) for v in box)
    if not (np.isfinite(b0) and np.isfinite(b1) and b0 < b1):
        raise ValueError('box must be (lo, hi) with lo < hi')
    t, w = np.polynomial.legendre.leggauss(int(n_gauss))
    t, w = 0.5 * (t + 1), 0.5 * w                   # nodes and weights on [0, 1]
    cuts = np.concatenate([[b0], edges[(edges > b0) & (edges < b1)], [b1]])
    xa, xb = edges[:-1], edges[1:]
    total = None
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        for tk, wk in zip(t, w):
            x0 = c0 + (c1 - c0) * tk
            m = np.clip(x0, xa, xb)                 # the kink, clipped into each cell
            acc = None
            for lo, hi in ((xa, m), (m, xb)):
                h = hi - lo
                xs = lo[:, None] + h[:, None] * t[None, :]
                vals = kernel(xs, np.full(xs.shape, x0))
                extra = (1,) * (vals.ndim - 2)
                part = (vals * w.reshape((1, -1) + extra)).sum(axis=1) * h.reshape((-1,) + extra)
                acc = part if acc is None else acc + part
            contrib = acc * (wk * (c1 - c0))
            total = contrib if total is None else total + contrib
    extra = (1,) * (total.ndim - 1)
    return total / ((b1 - b0) * (xb - xa).reshape((-1,) + extra))


# ------------------------------------------- B3/B4 static criticality (finite u)

def msr_static_det(nu_sigma_f: float, *, H: float, u: float, loop_time_s: float | None,
                   D: float, sigma_a: float, beta: float, lam: float) -> float:
    """Characteristic determinant of the static one-group MSR slab with one
    delayed group, finite fuel speed u (ANE 90 Eqs. (6)-(9), p. 94; lecture
    Eqs. (8.5)-(8.7), p. 5):
        D phi'' + ((1 - beta) nu_sigma_f - Sigma_a) phi + lambda C = 0,
        u C' = beta nu_sigma_f phi - lambda C,
        phi(0) = phi(H) = 0,  C(0) = C(H) exp(-lambda tau_L)
    (msrnoise coordinate z in [0, H]; open inlet C(0) = 0 for
    loop_time_s=None). The state y = (phi, phi', C) obeys y' = M y; with
    P = expm(M H) and y(0) = (0, s, c) the two remaining conditions are
    [[P01, P02], [h P21, h P22 - 1]] (s, c) = 0, h = exp(-lambda tau_L);
    the determinant of that 2 x 2 matrix is returned (zero at criticality).
    Independent of :mod:`msrnoise.flowing`.

    Single propagator: exact in exact arithmetic, but the entries grow like
    exp(rate H), rate = max(0, max Re eig(M)) the growth rate of the forward
    march (decaying modes, e.g. -lambda/u of a slow fuel, are harmless), and
    the determinant loses about rate H/ln 10 digits to cancellation.
    :func:`msr_critical_nu_sigma_f` uses it only while rate H <= 6
    (:data:`MSR_MS_GROWTH`; the ANE 90 slab: rate H = 3.9 at the scan's lower
    bound nu_sigma_f = Sigma_a, 0.72 at its root) and switches to
    the multiple-shooting system above."""
    P = _msr_propagator(nu_sigma_f, H=H, u=u, D=D, sigma_a=sigma_a, beta=beta, lam=lam)
    h = _loop_factor(loop_time_s, lam)
    return float(P[0, 1] * (h * P[2, 2] - 1) - P[0, 2] * h * P[2, 1])


# multiple shooting of the static MSR slab (msr_critical_nu_sigma_f): each
# segment's propagator grows by at most exp(MSR_MS_GROWTH); at most
# MSR_MS_MAX_SEGS segments (an SVD of 3 (n + 1) unknowns finds the null state)
MSR_MS_GROWTH = 6.0
MSR_MS_MAX_SEGS = 400
MSR_NULL_TOL = 1.0e-6          # flux-shape agreement of the n- and 2n-segment null states


def _loop_factor(loop_time_s, lam) -> float:
    if loop_time_s is None:
        return 0.0
    _finite_nonnegative(loop_time_s=loop_time_s)
    return math.exp(-lam * loop_time_s)


def _msr_matrix(nu_sigma_f, *, u, D, sigma_a, beta, lam) -> np.ndarray:
    _finite_positive(u=u, D=D, lam=lam)
    _finite_nonnegative(sigma_a=sigma_a, nu_sigma_f=nu_sigma_f)
    _check_beta(beta)
    return np.array([[0.0, 1.0, 0.0],
                     [-((1 - beta) * nu_sigma_f - sigma_a) / D, 0.0, -lam / D],
                     [beta * nu_sigma_f / u, 0.0, -lam / u]])


def _msr_propagator(nu_sigma_f, *, H, u, D, sigma_a, beta, lam) -> np.ndarray:
    _finite_positive(H=H)
    return la.expm(_msr_matrix(nu_sigma_f, u=u, D=D, sigma_a=sigma_a, beta=beta,
                               lam=lam) * H)


def _msr_block_system(nu_sigma_f, *, H, u, loop_time_s, D, sigma_a, beta, lam,
                      n_seg) -> np.ndarray:
    """Multiple-shooting form of the static system on n_seg equal segments:
    unknowns y_0..y_n (y = (phi, phi', C) at the nodes), rows phi_0 = 0,
    y_{k+1} - P_seg y_k = 0 (k = 0..n-1), phi_n = 0, C_0 - h C_n = 0. Its
    determinant is -(the 2 x 2 determinant of msr_static_det) in exact
    arithmetic (eliminate y_1..y_n: the identity blocks have determinant
    1), but every block grows by at most exp(rate H/n)."""
    M = _msr_matrix(nu_sigma_f, u=u, D=D, sigma_a=sigma_a, beta=beta, lam=lam)
    P = la.expm(M * (H / n_seg))
    h = _loop_factor(loop_time_s, lam)
    m = 3 * (n_seg + 1)
    A = np.zeros((m, m))
    A[0, 0] = 1.0
    eye = np.eye(3)
    for k in range(n_seg):
        r = 1 + 3 * k
        A[r:r + 3, 3 * k:3 * k + 3] = -P
        A[r:r + 3, 3 * k + 3:3 * k + 6] = eye
    A[m - 2, 3 * n_seg] = 1.0
    A[m - 1, 2] = 1.0
    A[m - 1, 3 * n_seg + 2] = -h
    return A


def _msr_segments(H, nu_values, **kw) -> int:
    """Segment count of a scan: ceil(rate H/MSR_MS_GROWTH), rate the largest
    growth rate max(0, max Re eig(M)) at the given nu_sigma_f values (fixed
    over the scan, so the determinant's sign convention is too); ValueError
    above MSR_MS_MAX_SEGS."""
    rate = max(max(0.0, float(np.linalg.eigvals(_msr_matrix(n, **kw)).real.max()))
               for n in nu_values)
    if not np.isfinite(rate):
        raise ValueError('non-finite stiffness rate of the static MSR system')
    n_seg = max(1, math.ceil(rate * H / MSR_MS_GROWTH))
    if n_seg > MSR_MS_MAX_SEGS:
        raise ValueError(f'the static MSR slab needs {n_seg} multiple-shooting segments '
                         f'(rate H = {rate * H:.1f}); at most {MSR_MS_MAX_SEGS} are supported')
    return n_seg


def msr_critical_nu_sigma_f(*, H: float, u: float, loop_time_s: float | None, D: float,
                            sigma_a: float, beta: float, lam: float,
                            return_state: bool = False, n_probe: int = 1001):
    """Critical nu_sigma_f at fixed Sigma_a of the finite-speed one-group MSR
    slab (the system of :func:`msr_static_det`; the B4 gate, ANE 90 Table 1,
    and the B3 criticality rule). The determinant is scanned upward from
    nu_sigma_f = Sigma_a to 1.01 x the prompt-critical bound
    (Sigma_a + D (pi/H)^2)/(1 - beta) and the first sign change (or exact
    zero) is refined: the fundamental is the smallest critical nu_sigma_f
    (the largest multiplication).

    Conditioning: the scan's growth rate (max(0, max Re eig(M)) at the
    bounds and the midpoint) fixes n = ceil(rate H/MSR_MS_GROWTH) segments. n = 1
    (rate H <= 6, e.g. the ANE 90 slab): the 2 x 2 determinant of
    :func:`msr_static_det`, brentq (xtol 1e-18). n > 1: the sign of the
    multiple-shooting determinant (:func:`_msr_block_system`, LU with
    pivoting), bisected to 4 eps relative; the single propagator would lose
    ~rate H/ln 10 digits (a spurious first sign change on the 3000 cm
    ANE 90-material slab, an exactly zero determinant at 6000 cm). More
    than MSR_MS_MAX_SEGS segments: ValueError.

    Checks (ValueError): the null state (the right singular vector of the
    n-segment system) and the 2n-segment one must agree in flux shape to
    MSR_NULL_TOL relative (numerically determined); the flux at ``n_probe``
    points, oriented by its largest |phi|, must exceed -1e-9 max|phi| (zero
    at the faces; single-signed: the fundamental). ``return_state``: also
    return (z, phi, C) at the probes, normalized to max phi = 1."""
    _finite_positive(H=H, u=u, D=D, lam=lam, sigma_a=sigma_a)
    _check_beta(beta)
    kw = dict(H=H, u=u, loop_time_s=loop_time_s, D=D, sigma_a=sigma_a, beta=beta, lam=lam)
    mkw = dict(u=u, D=D, sigma_a=sigma_a, beta=beta, lam=lam)
    lo = sigma_a
    hi = 1.01 * (sigma_a + D * (math.pi / H) ** 2) / (1 - beta)
    n_seg = _msr_segments(H, (lo, (lo + hi) / 2, hi), **mkw)
    grid = np.linspace(lo, hi, _SCAN_POINTS + 1)
    if n_seg == 1:
        d = np.array([msr_static_det(n, **kw) for n in grid])
    else:
        def sign(n):
            return float(np.linalg.slogdet(_msr_block_system(n, n_seg=n_seg, **kw))[0])
        d = np.array([sign(n) for n in grid])
    idx = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) <= 0)[0]
    if idx.size == 0:
        raise ValueError('no sign change of the characteristic determinant between '
                         'Sigma_a and the prompt-critical bound')
    i = int(idx[0])
    if d[i] == 0:
        root = float(grid[i])
    elif d[i + 1] == 0:
        root = float(grid[i + 1])
    elif n_seg == 1:
        root = brentq(lambda n: msr_static_det(n, **kw), grid[i], grid[i + 1],
                      xtol=1e-18, rtol=4 * np.finfo(float).eps, maxiter=200)
    else:
        a, b, s_a = float(grid[i]), float(grid[i + 1]), d[i]
        for _ in range(200):
            if b - a <= 4 * np.finfo(float).eps * abs(b):
                break
            mid = 0.5 * (a + b)
            s_m = sign(mid)
            if s_m == 0:
                a = b = mid
                break
            if s_m == s_a:
                a = mid
            else:
                b = mid
        root = 0.5 * (a + b)
    root = float(root)
    z, phi, C = _msr_null_state(root, n_probe=n_probe, n_seg=n_seg, **kw)
    z2, phi2, C2 = _msr_null_state(root, n_probe=n_probe, n_seg=2 * n_seg, **kw)
    gap = float(np.abs(phi - phi2).max())
    if not gap <= MSR_NULL_TOL:
        raise ValueError(f'the null state at nu_sigma_f = {root!r} is numerically undetermined '
                         f'(the {n_seg}- and {2 * n_seg}-segment flux shapes differ by '
                         f'{gap:.3e} of their maximum, above {MSR_NULL_TOL:g})')
    if phi.min() < -1e-9:
        raise ValueError(f'the root {root!r} has a sign-changing flux (min phi/max phi = '
                         f'{phi.min():.3e}): not the fundamental')
    return (root, (z, phi, C)) if return_state else root


def _msr_null_state(nu_sigma_f, *, H, u, loop_time_s, D, sigma_a, beta, lam, n_probe,
                    n_seg=1):
    """Null state at the probes z = linspace(0, H, n_probe), normalized by
    its largest |phi|. n_seg = 1: the 2 x 2 single-propagator system and
    expm(M z) y0 (unchanged for rate H <= 6); n_seg > 1: the right singular
    vector of the multiple-shooting system, each probe propagated from its
    segment's left node."""
    M = _msr_matrix(nu_sigma_f, u=u, D=D, sigma_a=sigma_a, beta=beta, lam=lam)
    z = np.linspace(0.0, H, n_probe)
    if n_seg == 1:
        P = la.expm(M * H)
        h = _loop_factor(loop_time_s, lam)
        A = np.array([[P[0, 1], P[0, 2]], [h * P[2, 1], h * P[2, 2] - 1]])
        # null vector of the 2 x 2 system: the right singular vector of s_min
        _, _, vh = np.linalg.svd(A)
        s1, c0 = vh[-1]
        y0 = np.array([0.0, s1, c0])
        Y = np.array([la.expm(M * zz) @ y0 for zz in z])
    else:
        A = _msr_block_system(nu_sigma_f, H=H, u=u, loop_time_s=loop_time_s, D=D,
                              sigma_a=sigma_a, beta=beta, lam=lam, n_seg=n_seg)
        _, _, vh = np.linalg.svd(A)
        nodes = vh[-1].reshape(n_seg + 1, 3)
        hs = H / n_seg
        k = np.minimum((z / hs).astype(int), n_seg - 1)
        Y = np.array([la.expm(M * (zz - kk * hs)) @ nodes[kk] for zz, kk in zip(z, k)])
    phi, C = Y[:, 0], Y[:, 2]
    scale = phi[np.argmax(np.abs(phi))]
    return z, phi / scale, C / scale


# --------------------------------------------------------------- B5 (two groups)

def b5_cross_sections(omega, *, D1, D2, nu_sigma_f1, nu_sigma_f2, sigma_a1, sigma_a2,
                      sigma_r, beta, lam, v1, v2):
    """SSM 2013:04 p. 28 (below Eq. (30)): Sigma_1(omega) = Sigma_a1 + Sigma_R
    + i omega/v1 - nu_sigma_f1(omega), Sigma_2(omega) = Sigma_a2 + i omega/v2,
    nu_sigma_f,i(omega) = nu_sigma_f,i (1 - beta i omega/(lambda + i omega)).
    Returns (Sigma_1, Sigma_2, nu_sigma_f2(omega))."""
    _finite_positive(D1=D1, D2=D2, lam=lam, v1=v1, v2=v2)
    _finite_nonnegative(nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
                        sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r)
    _check_beta(beta)
    s = 1j * _omega(omega)
    red = 1 - beta * s / (lam + s)
    S1 = sigma_a1 + sigma_r + s / v1 - nu_sigma_f1 * red
    S2 = sigma_a2 + s / v2
    return S1, S2, nu_sigma_f2 * red


def b5_roots(omega, **xs):
    """SSM Eqs. (35)-(36), p. 29: mu^2 and nu^2 (here kappa^2) with
    (d^2 + mu^2)(d^2 - kappa^2) = det(L)/(D1 D2):
        mu^2 = -S/2 + sqrt(S^2/4 - P),  kappa^2 = S/2 + sqrt(S^2/4 - P),
    S = Sigma_1/D1 + Sigma_2/D2, P = (Sigma_1 Sigma_2 - Sigma_R nu_sigma_f2)/(D1 D2)
    (principal square root, as printed). The root formed without
    cancellation is computed directly and the other from mu^2 kappa^2 = -P
    (Vieta). Keyword arguments as :func:`b5_cross_sections`."""
    S1, S2, nsf2 = b5_cross_sections(omega, **xs)
    D1, D2, sr = xs['D1'], xs['D2'], xs['sigma_r']
    S = S1 / D1 + S2 / D2
    P = (S1 * S2 - sr * nsf2) / (D1 * D2)
    r = np.sqrt(S * S / 4 - P)
    kappa_direct = (np.conj(S) * r).real >= 0      # S/2 + r without cancellation
    with np.errstate(divide='ignore', invalid='ignore'):
        kappa2 = np.where(kappa_direct, S / 2 + r, -P / (-S / 2 + r))
        mu2 = np.where(kappa_direct, -P / (S / 2 + r), -S / 2 + r)
    return mu2, kappa2


def b5_green_matrix(z, z0, omega, *, H: float, D1: float, D2: float, nu_sigma_f1: float,
                    nu_sigma_f2: float, sigma_a1: float, sigma_a2: float, sigma_r: float,
                    beta: float, lam: float, v1: float, v2: float, form: str) -> np.ndarray:
    """B5: two-group static-fuel Green's matrix, zero flux at z = 0, H, all
    fission neutrons born fast (SSM 2013:04 Eqs. (30)-(40), pp. 28-30):
        [[D1 d^2 - Sigma_1(omega), nu_sigma_f2(omega)],
         [Sigma_R, D2 d^2 - Sigma_2(omega)]] G(z, z0) = I delta(z - z0),
    G = adj(L) G_i with (Eq. (34))
        G_i = [g_mu - g_kappa] / (D1 D2 (mu^2 + kappa^2)),
        g_mu = sin(mu z<) sin(mu (H - z>))/(mu sin mu H),
        g_kappa = sinh(kappa z<) sinh(kappa (H - z>))/(kappa sinh kappa H),
    and Eqs. (37)-(40): G11 = (D2 d^2 - Sigma_2) G_i, G21 = -Sigma_R G_i,
    G12 = -nu_sigma_f2(omega) G_i, G22 = (D1 d^2 - Sigma_1) G_i, where
    d^2 G_i = -(mu^2 g_mu + kappa^2 g_kappa)/(D1 D2 (mu^2 + kappa^2)) (the
    delta functions of d^2 g_mu and d^2 g_kappa cancel). G[..., i, j] is the
    response in group i+1 to a unit source in group j+1 (``form='D'``, as
    printed); ``form='grad2'`` returns G[i, j] D_j (each row of L divided
    by its D). z, z0 in [0, H] (= msrnoise coordinates); broadcast with
    omega; result shape broadcast + (2, 2)."""
    _check_form(form)
    _finite_positive(H=H)
    xs = dict(D1=D1, D2=D2, nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
              sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r, beta=beta, lam=lam,
              v1=v1, v2=v2)
    z = _positions(z, 0.0, H, 'z')
    z0 = _positions(z0, 0.0, H, 'z0')
    S1, S2, nsf2 = b5_cross_sections(omega, **xs)
    mu2, kappa2 = b5_roots(omega, **xs)
    S1, S2, nsf2, mu2, kappa2, z, z0 = np.broadcast_arrays(S1, S2, nsf2, mu2, kappa2, z, z0)
    zlo, zhi = np.minimum(z, z0), np.maximum(z, z0)
    g_mu = _sinh_ratio(1j * np.sqrt(mu2), zlo, zhi, H)
    g_kappa = _sinh_ratio(np.sqrt(kappa2), zlo, zhi, H)
    norm = D1 * D2 * (mu2 + kappa2)
    Gi = (g_mu - g_kappa) / norm
    d2Gi = -(mu2 * g_mu + kappa2 * g_kappa) / norm
    G = np.empty(Gi.shape + (2, 2), dtype=complex)
    G[..., 0, 0] = D2 * d2Gi - S2 * Gi
    G[..., 0, 1] = -nsf2 * Gi
    G[..., 1, 0] = -sigma_r * Gi
    G[..., 1, 1] = D1 * d2Gi - S1 * Gi
    if form == 'grad2':
        G = G * np.array([D1, D2])
    return G


def b5_static_fluxes(z, *, H: float, D2: float, sigma_a2: float, sigma_r: float):
    """SSM Eqs. (25)-(26), pp. 27-28: phi1 = sin(B0 z), phi2 = Sigma_R/(Sigma_a2
    + D2 B0^2) sin(B0 z), B0 = pi/H (maximum fast flux 1). These are the
    printed analytic shapes; Table 9's data are not critical with them
    (see :func:`b5_k`)."""
    _finite_positive(H=H, D2=D2)
    _finite_nonnegative(sigma_a2=sigma_a2, sigma_r=sigma_r)
    z = _positions(z, 0.0, H, 'z')
    B0 = math.pi / H
    s = np.sin(B0 * z)
    return s, sigma_r / (sigma_a2 + D2 * B0 ** 2) * s


def b5_k(*, H: float, D1: float, D2: float, nu_sigma_f1: float, nu_sigma_f2: float,
         sigma_a1: float, sigma_a2: float, sigma_r: float) -> float:
    """Multiplication factor of the bare two-group slab with buckling
    B0 = pi/H and chi = (1, 0) (every fission neutron born fast):
    k = [nu_sigma_f1 + nu_sigma_f2 Sigma_R/(Sigma_a2 + D2 B0^2)]
        / (Sigma_a1 + Sigma_R + D1 B0^2).
    The SSM Fig. 18 interpretation 'nu_sigma_f/k' divides both nu_sigma_f
    by this k."""
    _finite_positive(H=H, D1=D1, D2=D2)
    _finite_nonnegative(nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2, sigma_a1=sigma_a1,
                        sigma_a2=sigma_a2, sigma_r=sigma_r)
    B2 = (math.pi / H) ** 2
    return ((nu_sigma_f1 + nu_sigma_f2 * sigma_r / (sigma_a2 + D2 * B2))
            / (sigma_a1 + sigma_r + D1 * B2))


# --------------------------------------------------------------- S021 (two groups, u = infinity)
#
# A. Jonsson, I. Pazsit, Two-group theory of neutron noise in molten salt reactors,
# Ann. Nucl. Energy 38 (2011) 1238-1251 (S021; TASK-20261003-01 P4c), Section 3: infinite
# fuel speed. D form throughout (rows D_g d^2/dx^2 - ..., as printed), centred x in
# [-a, a], zero flux at +-a, fast fission neglected (nu_sigma_f is the thermal one), every
# neutron (prompt and delayed) born fast, Sigma_1 = Sigma_a1 + Sigma_R, one precursor
# family mixed uniformly over the circuit of length T = H + L (Eq. (12)):
#   D1 phi1'' - Sigma_1(omega) phi1 + (1 - beta) nu_sigma_f phi2
#        + (beta nu_sigma_f/T) (lambda/(lambda + i omega)) int_{-a}^{a} phi2 dx' = S_1,
#   D2 phi2'' - Sigma_2(omega) phi2 + Sigma_R phi1 = S_2,
# Sigma_j(omega) = Sigma_j + i omega/v_j (Eqs. (21)-(22), p. 1243; omega = 0: Eqs.
# (12)-(13), p. 1240). Re-derived here; errata recorded in
# configs/benchmarks/jonsson2011_2g.yaml: the printed Eq. (19) (p. 1241) and Eq. (41)
# (p. 1246) carry three wrong signs, (1 - mu^2/nu^2) for (1 + mu^2/nu^2),
# (1 - mu^2 c_mu/(nu^2 c_nu)) for (1 + ...), and "- (2/nu sinh(nu a) - 2a cosh(nu a))
# (mu^2/nu^2) cos(mu a)/cosh(nu a)" for "+ ...".

def s021_roots(omega, *, D1: float, D2: float, sigma_1: float, sigma_2: float,
               sigma_r: float, nu_sigma_f: float, beta: float, v1: float, v2: float):
    """S021 Eqs. (16)-(17) (omega = 0, p. 1240) and (30)-(31) (p. 1245): mu^2 and
    nu^2 with
        (D1 mu^2 + Sigma_1(omega))(D2 mu^2 + Sigma_2(omega)) = F Sigma_R,
        (D1 nu^2 - Sigma_1(omega))(D2 nu^2 - Sigma_2(omega)) = F Sigma_R,
    F = (1 - beta) nu_sigma_f (the prompt part; Eq. (27)):
        mu^2 = -S/2 + sqrt(S^2/4 - P),  nu^2 = S/2 + sqrt(S^2/4 - P),
    S = Sigma_1(omega)/D1 + Sigma_2(omega)/D2, P = (Sigma_1(omega) Sigma_2(omega)
    - Sigma_R F)/(D1 D2) (principal square root, as printed). The root formed
    without cancellation is computed directly and the other from mu^2 nu^2 = -P
    (Vieta). Returns (mu^2, nu^2, Sigma_1(omega), Sigma_2(omega))."""
    _finite_positive(D1=D1, D2=D2, v1=v1, v2=v2)
    _finite_nonnegative(sigma_1=sigma_1, sigma_2=sigma_2, sigma_r=sigma_r,
                        nu_sigma_f=nu_sigma_f)
    _check_beta(beta)
    s = 1j * _omega(omega)
    S1 = sigma_1 + s / v1
    S2 = sigma_2 + s / v2
    F = (1 - beta) * nu_sigma_f
    S = S1 / D1 + S2 / D2
    P = (S1 * S2 - sigma_r * F) / (D1 * D2)
    r = np.sqrt(S * S / 4 - P)
    nu_direct = (np.conj(S) * r).real >= 0          # S/2 + r without cancellation
    with np.errstate(divide='ignore', invalid='ignore'):
        nu2 = np.where(nu_direct, S / 2 + r, -P / (-S / 2 + r))
        mu2 = np.where(nu_direct, -P / (S / 2 + r), -S / 2 + r)
    return mu2, nu2, S1, S2


def _sinc_cos(w: np.ndarray) -> np.ndarray:
    """(sin w / w - cos w)/w^2 (even in w; series for |w| < 0.05)."""
    w = np.asarray(w, dtype=complex)
    out = np.empty_like(w)
    small = np.abs(w) < _SERIES_W
    w2 = w[small] ** 2
    out[small] = 1 / 3 + w2 * (-1 / 30 + w2 * (1 / 840 + w2 * (-1 / 45360 + w2 / 3991680)))
    wb = w[~small]
    out[~small] = (np.sin(wb) / wb - np.cos(wb)) / (wb * wb)
    return out


def _s021_static_parts(nu_sigma_f, *, H, L, D1, D2, sigma_1, sigma_2, sigma_r, beta):
    mu2, nu2, S1, S2 = s021_roots(0.0, D1=D1, D2=D2, sigma_1=sigma_1, sigma_2=sigma_2,
                                  sigma_r=sigma_r, nu_sigma_f=nu_sigma_f, beta=beta,
                                  v1=1.0, v2=1.0)
    mu2, nu2 = complex(mu2), complex(nu2)
    c_mu = sigma_r / (sigma_2 + D2 * mu2)
    c_nu = sigma_r / (sigma_2 - D2 * nu2)
    a = H / 2
    w = np.sqrt(mu2) * a
    nu = np.sqrt(nu2)
    return dict(mu2=mu2, nu2=nu2, c_mu=c_mu, c_nu=c_nu, a=a, T=H + L, w=w, nu=nu,
                F=(1 - beta) * nu_sigma_f)


def s021_criticality_residual(nu_sigma_f: float, *, H: float, L: float, D1: float,
                              D2: float, sigma_1: float, sigma_2: float, sigma_r: float,
                              beta: float, printed: bool = False) -> float:
    """S021 u = infinity criticality (the condition below Eqs. (14)-(18), p. 1240),
    re-derived from Eqs. (12)-(18): with phi0 = A [1, c_mu] (cos mu x - cos mu a)
    + B [1, c_nu] (cosh nu x - cosh nu a), c_mu = Sigma_R/(Sigma_2 + D2 mu^2), c_nu
    = Sigma_R/(Sigma_2 - D2 nu^2) (Eq. (15)), B = mu^2 c_mu cos(mu a)/(nu^2 c_nu
    cosh(nu a)) A (Eq. (18)), the constant terms of Eq. (12) give
        cos(mu a) [-F c_mu (1 + mu^2/nu^2) + Sigma_1 (1 + mu^2 c_mu/(nu^2 c_nu))]
        + (beta nu_sigma_f/T) c_mu [(2/mu) sin(mu a) - 2a cos(mu a)
          + ((2/nu) sinh(nu a) - 2a cosh(nu a)) (mu^2/nu^2) cos(mu a)/cosh(nu a)] = 0,
    F = (1 - beta) nu_sigma_f, T = H + L. ``printed=True`` evaluates Eq. (19) as
    printed (p. 1241: the three signs flipped, see the section comment), whose root
    is not a static state of Eqs. (12)-(13). Returned divided by mu^2 (the trivial
    root mu = 0 removed: both brackets vanish there), real for mu^2 of either sign;
    the sign convention is that of the equation as written."""
    _finite_positive(H=H, D1=D1, D2=D2)
    _finite_nonnegative(L=L)
    q = _s021_static_parts(nu_sigma_f, H=H, L=L, D1=D1, D2=D2, sigma_1=sigma_1,
                           sigma_2=sigma_2, sigma_r=sigma_r, beta=beta)
    mu2, nu2, c_mu, c_nu, a, T, w, nu = (q[k] for k in ('mu2', 'nu2', 'c_mu', 'c_nu', 'a',
                                                         'T', 'w', 'nu'))
    sg = -1.0 if printed else 1.0
    # [-F c_mu (1 + sg mu^2/nu^2) + Sigma_1 (1 + sg mu^2 c_mu/(nu^2 c_nu))]/mu^2, with
    # F c_mu = D1 mu^2 + Sigma_1 (the characteristic equation): exact division by mu^2
    first = (-D1 * (1 + sg * mu2 / nu2) - sg * sigma_1 / nu2
             + sg * sigma_1 * c_mu / (nu2 * c_nu))
    cosw = np.cos(w)
    tail = (2 * np.tanh(nu * a) / nu - 2 * a) / nu2 * cosw   # ((2/nu) tanh - 2a) cos(mu a)/nu^2
    bracket = 2 * a ** 3 * complex(_sinc_cos(np.array([w]))[0]) + sg * tail
    val = cosw * first + beta * nu_sigma_f / T * c_mu * bracket
    return float(np.real(val))


def s021_critical_nu_sigma_f(*, H: float, L: float, D1: float, D2: float, sigma_1: float,
                             sigma_2: float, sigma_r: float, beta: float,
                             printed: bool = False) -> float:
    """The smallest root nu_sigma_f of :func:`s021_criticality_residual` above the
    trivial point mu = 0 (nu_sigma_f = Sigma_1 Sigma_2/(Sigma_R (1 - beta))): a
    2000-cell grid over [1, 2] times that value, the first sign change (or exact
    zero) bisected by brentq (xtol 1e-18). Derived form (``printed=False``): the
    fundamental, required to lie below the prompt-critical bound (mu a < pi/2) with
    a positive static flux in both groups at 401 interior points (ValueError
    otherwise). ``printed=True``: the root of the printed Eq. (19) (no static state;
    for the source-problem interpretation crit_printed19 of the S021 figures)."""
    _finite_positive(H=H, D1=D1, D2=D2, sigma_1=sigma_1, sigma_2=sigma_2, sigma_r=sigma_r)
    _finite_nonnegative(L=L)
    _check_beta(beta)
    if beta == 0:
        raise ValueError('beta = 0: no delayed neutrons, the criticality is the static one')
    kw = dict(H=H, L=L, D1=D1, D2=D2, sigma_1=sigma_1, sigma_2=sigma_2, sigma_r=sigma_r,
              beta=beta, printed=printed)
    lo = sigma_1 * sigma_2 / (sigma_r * (1 - beta))
    grid = np.linspace(lo, 2 * lo, 2001)
    vals = np.array([s021_criticality_residual(n, **kw) for n in grid])
    hit = np.nonzero((vals[:-1] * vals[1:] < 0) | (vals[1:] == 0))[0]
    if hit.size == 0:
        raise ValueError('no sign change of the S021 criticality residual in '
                         f'[{lo:.6e}, {2 * lo:.6e}] /cm')
    i = int(hit[0])
    if vals[i + 1] == 0:
        root = float(grid[i + 1])
    else:
        root = brentq(lambda n: s021_criticality_residual(n, **kw), grid[i], grid[i + 1],
                      xtol=1e-18, rtol=4 * np.finfo(float).eps, maxiter=200)
    if not printed:
        q = _s021_static_parts(root, H=H, L=L, D1=D1, D2=D2, sigma_1=sigma_1,
                               sigma_2=sigma_2, sigma_r=sigma_r, beta=beta)
        if not (q['mu2'].real > 0 and q['w'].real < math.pi / 2):
            raise ValueError('the S021 root found is not the fundamental (mu a >= pi/2: '
                             'beyond prompt critical)')
        a = H / 2
        p1, p2, _ = s021_static_state(np.linspace(-a, a, 403)[1:-1], H=H, L=L, D1=D1, D2=D2,
                                      sigma_1=sigma_1, sigma_2=sigma_2, sigma_r=sigma_r,
                                      nu_sigma_f=root, beta=beta, lam=1.0)
        if not (np.all(p1 > 0) and np.all(p2 > 0)):
            raise ValueError('the S021 root found has a static flux that is not positive')
    return float(root)


def s021_static_state(x, *, H: float, L: float, D1: float, D2: float, sigma_1: float,
                      sigma_2: float, sigma_r: float, nu_sigma_f: float, beta: float,
                      lam: float) -> tuple[np.ndarray, np.ndarray, float]:
    """S021 u = infinity static fluxes, Eq. (14) with A = 1 (p. 1240):
        phi1 = (cos mu x - cos mu a) + B (cosh nu x - cosh nu a),
        phi2 = c_mu (cos mu x - cos mu a) + B c_nu (cosh nu x - cosh nu a),
    B = mu^2 c_mu cos(mu a)/(nu^2 c_nu cosh(nu a)) (Eq. (18)), mu, nu of Eqs.
    (16)-(17), c_mu, c_nu of Eq. (15); and the uniform precursor density
    C0 = beta nu_sigma_f/(lambda T) int_{-a}^{a} phi2 dx (Eq. (12), T = H + L), the
    integral in closed form. Pass the critical nu_sigma_f
    (:func:`s021_critical_nu_sigma_f`): the shape solves Eqs. (12)-(13) only there.
    Evaluated as cos(mu a) [p_mu(x) + (mu^2 c_mu/(nu^2 c_nu)) p_nu(x)] with
    p(x) = cosh(kx)/cosh(ka) - 1 in the overflow-free form of :func:`b2_green`.
    x centred in [-H/2, H/2]. Returns (phi1, phi2, C0)."""
    _finite_positive(H=H, D1=D1, D2=D2, lam=lam)
    _finite_nonnegative(L=L)
    q = _s021_static_parts(nu_sigma_f, H=H, L=L, D1=D1, D2=D2, sigma_1=sigma_1,
                           sigma_2=sigma_2, sigma_r=sigma_r, beta=beta)
    a, T = q['a'], q['T']
    x = _positions(x, -a, a, 'x')
    k_mu = _right_half(np.array(1j * np.sqrt(q['mu2'])))
    k_nu = _right_half(np.array(q['nu']))
    ratio = q['mu2'] * q['c_mu'] / (q['nu2'] * q['c_nu'])
    cosw = np.cos(q['w'])
    pm, pn = _s021_p(k_mu, x, a), _s021_p(k_nu, x, a)
    phi1 = cosw * (pm + ratio * pn)
    phi2 = cosw * (q['c_mu'] * pm + ratio * q['c_nu'] * pn)
    integral = cosw * (q['c_mu'] * (-2 * a) * _one_minus_tanh_ratio(np.array([k_mu * a]))[0]
                       + ratio * q['c_nu'] * (-2 * a)
                       * _one_minus_tanh_ratio(np.array([k_nu * a]))[0])
    C0 = beta * nu_sigma_f / (lam * T) * integral
    return np.real(phi1), np.real(phi2), float(np.real(C0))


def _s021_p(k, y, a):
    """cosh(k y)/cosh(k a) - 1 (= cos(mu y)/cos(mu a) - 1 for k = i mu), Re k >= 0."""
    q = np.exp(-2 * k * a)
    return -np.expm1(-k * (a + y)) * np.expm1(-k * (a - y)) / (1 + q)


def s021_green_matrix(x, x0, omega, *, H: float, L: float, D1: float, D2: float,
                      sigma_1: float, sigma_2: float, sigma_r: float, nu_sigma_f: float,
                      beta: float, lam: float, v1: float, v2: float,
                      form: str) -> np.ndarray:
    """S021 u = infinity Green's matrix (Eqs. (23)-(41), pp. 1244-1246), re-derived:
    M G = I delta(x - x0), M = [[D1 d^2 - Sigma_1(omega), F + K int_{-a}^{a} dx],
    [Sigma_R, D2 d^2 - Sigma_2(omega)]] (Eq. (24)), F = (1 - beta) nu_sigma_f,
    K = (beta nu_sigma_f/T)(lambda/(lambda + i omega)), T = H + L; G[..., i, j] the
    response in group i+1 to a unit source in group j+1 (Eq. (25)). G = G_i + G_h:
    * G_i (Eqs. (26)-(36)): the Green's matrix of M' (M without the integral term),
      G_i = adj(M') g with g = [sin mu(a + x<) sin mu(a - x>)/(mu sin 2 mu a)
      - sinh nu(a + x<) sinh nu(a - x>)/(nu sinh 2 nu a)]/(D1 D2 (mu^2 + nu^2))
      (Eq. (32)): G11_i = (D2 d^2 - Sigma_2(omega)) g, G12_i = -F g,
      G21_i = -Sigma_R g, G22_i = (D1 d^2 - Sigma_1(omega)) g (Eqs. (33)-(36)),
      d^2 g = -(mu^2 g_mu + nu^2 g_nu)/(D1 D2 (mu^2 + nu^2)) (the delta functions
      cancel), mu, nu of Eqs. (30)-(31) (:func:`s021_roots`);
    * G_h (Eqs. (37)-(41)): column j = A_j [1, c_mu] (cos mu x - cos mu a)
      + B_j [1, c_nu] (cosh nu x - cosh nu a), c_mu = Sigma_R/(Sigma_2(omega)
      + D2 mu^2), c_nu = Sigma_R/(Sigma_2(omega) - D2 nu^2) (Eqs. (38)-(39)),
      B_j = mu^2 c_mu cos(mu a)/(nu^2 c_nu cosh(nu a)) A_j (Eq. (40)), and A_j from
      the constant terms of the first row (Eq. (41) re-derived; the printed one
      carries the three sign errata of Eq. (19)):
        cos(mu a) A_j {[-F c_mu (1 + mu^2/nu^2) + Sigma_1(omega)(1 + mu^2 c_mu/(nu^2 c_nu))]
        + K c_mu [(2/mu) tan(mu a) - 2a + ((2/nu) tanh(nu a) - 2a) mu^2/nu^2]}
        = -K int_{-a}^{a} G2j_i(x, x0) dx,
      the integrals in closed form (int g dx = (p_mu(x0)/mu^2 + p_nu(x0)/nu^2)/(D1
      D2 (mu^2 + nu^2)), int d^2 g dx = (p_nu(x0) - p_mu(x0))/(D1 D2 (mu^2 + nu^2)),
      p(y) = cos(mu y)/cos(mu a) - 1, resp. cosh(nu y)/cosh(nu a) - 1).
    Overflow-free scaled forms (:func:`_sinh_ratio`, p in the form of
    :func:`b2_green`, tanh ratios by :func:`_one_minus_tanh_ratio`).
    ``form='D'`` as printed; ``form='grad2'`` returns G[i, j] D_j (each row of M
    divided by its D). x, x0 centred in [-H/2, H/2]; broadcast with omega; result
    shape broadcast + (2, 2)."""
    _check_form(form)
    _finite_positive(H=H, lam=lam)
    _finite_nonnegative(L=L)
    a, T = H / 2, H + L
    x = _positions(x, -a, a, 'x')
    x0 = _positions(x0, -a, a, 'x0')
    mu2, nu2, S1, S2 = s021_roots(omega, D1=D1, D2=D2, sigma_1=sigma_1, sigma_2=sigma_2,
                                  sigma_r=sigma_r, nu_sigma_f=nu_sigma_f, beta=beta,
                                  v1=v1, v2=v2)
    s = 1j * _omega(omega)
    K = beta * nu_sigma_f / T * lam / (lam + s)
    F = (1 - beta) * nu_sigma_f
    mu2, nu2, S1, S2, K, x, x0 = np.broadcast_arrays(mu2, nu2, S1, S2, K, x, x0)
    k_mu = _right_half(1j * np.sqrt(mu2.astype(complex)))
    k_nu = _right_half(np.sqrt(nu2.astype(complex)))
    zlo, zhi = np.minimum(x, x0) + a, np.maximum(x, x0) + a
    h_mu = _sinh_ratio(k_mu, zlo, zhi, H)
    h_nu = _sinh_ratio(k_nu, zlo, zhi, H)
    norm = D1 * D2 * (mu2 + nu2)
    g = (h_mu - h_nu) / norm
    d2g = -(mu2 * h_mu + nu2 * h_nu) / norm
    G = np.empty(g.shape + (2, 2), dtype=complex)
    G[..., 0, 0] = D2 * d2g - S2 * g
    G[..., 0, 1] = -F * g
    G[..., 1, 0] = -sigma_r * g
    G[..., 1, 1] = D1 * d2g - S1 * g
    c_mu = sigma_r / (S2 + D2 * mu2)
    c_nu = sigma_r / (S2 - D2 * nu2)
    ratio = mu2 * c_mu / (nu2 * c_nu)
    pm0, pn0 = _s021_p(k_mu, x0, a), _s021_p(k_nu, x0, a)
    int_g = (pm0 / mu2 + pn0 / nu2) / norm
    int_d2g = (pn0 - pm0) / norm
    int_i = (-sigma_r * int_g, D1 * int_d2g - S1 * int_g)      # int G21_i, int G22_i
    Q = (-F * c_mu * (1 + mu2 / nu2) + S1 * (1 + ratio)
         + K * c_mu * (-2 * a) * (_one_minus_tanh_ratio(k_mu * a)
                                  + _one_minus_tanh_ratio(k_nu * a) * mu2 / nu2))
    pm, pn = _s021_p(k_mu, x, a), _s021_p(k_nu, x, a)
    for j in (0, 1):
        A = -K * int_i[j] / Q                                    # A_j cos(mu a)
        B = ratio * A                                            # B_j cosh(nu a)
        G[..., 0, j] += A * pm + B * pn
        G[..., 1, j] += A * c_mu * pm + B * c_nu * pn
    if form == 'grad2':
        G = G * np.array([D1, D2])
    return G


# --------------------------------------------------------------- rule T-C

def tc_allowance(anchor: float, sigma: float, *, scale: str, kind: str = 'value') -> float:
    """Rule T-C allowance (TASK-20261003-01): linear axes max(3 sigma,
    0.03 |anchor|) (data units); log axes max(3 sigma, 0.013) in log10
    units (sigma in decades); positions (``kind='position'``, peaks and
    ripples) max(3 sigma, 0.02 |anchor|), on either axis scale (``scale``
    is validated for every kind)."""
    if not (np.isfinite(anchor) and np.isfinite(sigma) and sigma >= 0):
        raise ValueError('anchor and sigma must be finite, sigma >= 0')
    if scale not in ('linear', 'log'):
        raise ValueError(f"scale must be 'linear' or 'log' (got {scale!r})")
    if kind == 'position':
        return max(TC_SIGMA_FACTOR * sigma, TC_POSITION_REL * abs(anchor))
    if kind != 'value':
        raise ValueError(f"kind must be 'value' or 'position' (got {kind!r})")
    if scale == 'linear':
        return max(TC_SIGMA_FACTOR * sigma, TC_LINEAR_REL * abs(anchor))
    return max(TC_SIGMA_FACTOR * sigma, TC_LOG_DECADES)


def _tc_ratio(deviation: float, allowance: float) -> float:
    """deviation/allowance; a zero allowance (anchor 0 with sigma 0, possible
    only for hand-built definitions: load_benchmark requires sigma > 0) gives
    0 for an exact match and infinity otherwise."""
    if allowance > 0:
        return deviation / allowance
    return 0.0 if deviation == 0 else math.inf


def tc_check(model: float, anchor: float, sigma: float, *, scale: str,
             kind: str = 'value') -> dict:
    """One anchor under rule T-C: {'passed', 'deviation', 'allowance'}; the
    deviation is |model - anchor| (linear, positions) or
    |log10 model - log10 anchor| (log; model and anchor > 0)."""
    allowance = tc_allowance(anchor, sigma, scale=scale, kind=kind)
    if not np.isfinite(model):
        return {'passed': False, 'deviation': math.inf, 'allowance': allowance}
    if kind == 'value' and scale == 'log':
        if model <= 0 or anchor <= 0:
            raise ValueError('log-axis values must be positive')
        dev = abs(math.log10(model) - math.log10(anchor))
    else:
        dev = abs(model - anchor)
    return {'passed': bool(dev <= allowance), 'deviation': float(dev),
            'allowance': float(allowance)}


# ------------------------------------------- phases and recirculation ripples (P3)

PHASE_DISPLAY_LO = -2.0*math.pi      # ANE 90 figures show phases in [-2 pi, 0)


def wrap_phase(phase, lo: float = PHASE_DISPLAY_LO) -> np.ndarray:
    """phase (rad) mapped into [lo, lo + 2 pi): the display range of the
    ANE 90 phase panels for the default lo = -2 pi (TASK-20261003-01 P3)."""
    ph = np.asarray(phase, dtype=float)
    if np.any(~np.isfinite(ph)) or not np.isfinite(lo):
        raise ValueError('phase and lo must be finite (rad)')
    return lo+np.mod(ph-lo, 2.0*math.pi)


def phase_deviation(model: float, anchor: float) -> float:
    """|model - anchor| mod 2 pi, in [0, pi] (rad): phases are compared mod
    2 pi (rule T-C on a phase panel; TASK-20261003-01 P3)."""
    if not (np.isfinite(model) and np.isfinite(anchor)):
        return math.inf
    d = math.fmod(model-anchor, 2.0*math.pi)
    d = abs(d)
    return min(d, 2.0*math.pi-d)


def tc_check_phase(model: float, anchor: float, sigma: float) -> dict:
    """One phase anchor under rule T-C: the linear-axis allowance on the
    displayed anchor, max(3 sigma, 0.03 |anchor|), against the deviation
    taken mod 2 pi (:func:`phase_deviation`). Returns {'passed',
    'deviation', 'allowance'} as :func:`tc_check`."""
    allowance = tc_allowance(anchor, sigma, scale='linear')
    dev = phase_deviation(model, anchor)
    return {'passed': bool(dev <= allowance), 'deviation': float(dev),
            'allowance': float(allowance)}


def recirculation_frequency(k: int, *, u: float, H: float, L: float) -> float:
    """omega_k = 2 pi k u/(H + L) (rad/s): the k-th ripple of an MSR
    transfer function, the inverse total recirculation time tau = (H + L)/u
    times 2 pi k (lecture 8 p. 27; ANE 90 p. 97: 0.449 k rad/s for its
    Table 1 slab)."""
    _finite_positive(u=u, H=H)
    _finite_nonnegative(L=L)
    if isinstance(k, bool) or int(k) != k or k < 1:
        raise ValueError('k must be a positive integer')
    return 2.0*math.pi*int(k)*u/(H+L)


# ------------------------------------------- closed-form figure evaluation (rule T-C)

def _lecture_curve(defn: dict, benchmark: str, system: str, settings: dict) -> tuple:
    """(closed-form function, keyword arguments) of a lecture8_1g curve under
    an interpretation's settings: green_form (grad2 | D), v_rule (own |
    common_traditional), criticality (fixed_sigma_a | fixed_nu_sigma_f)."""
    missing = [k for k in ('green_form', 'v_rule', 'criticality') if k not in settings]
    if missing:
        raise ValueError(f'settings {settings!r} are not a Green\'s-function interpretation '
                         f'(missing {missing}): figure_model and evaluate_figure evaluate '
                         'closed-form Green\'s-function curves only (a static-state figure such '
                         'as fig8_02 needs the flowing solver for its finite-u curves, and its '
                         'per_curve_maximum interpretations per_curve_maximum_scale)')
    p = {k: q['value'] for k, q in defn['parameters'].items()}
    s = {k: q['value'] for k, q in defn['systems'][system].items()}
    H, L = s['H'], s['L']
    D, sa, beta, lam = p['D'], p['sigma_a'], p['beta'], p['lambda']
    n_trad = lecture_traditional_nu_sigma_f(H=H, D=D, sigma_a=sa)
    form, v_rule, crit = settings['green_form'], settings['v_rule'], settings['criticality']
    _check_form(form)
    if v_rule not in ('own', 'common_traditional'):
        raise ValueError(f'v_rule must be own or common_traditional (got {v_rule!r})')
    if crit not in ('fixed_sigma_a', 'fixed_nu_sigma_f'):
        raise ValueError(f'criticality must be fixed_sigma_a or fixed_nu_sigma_f (got {crit!r})')
    if benchmark == 'B1':
        nsf, fn, kw = n_trad, b1_green, {}
    elif benchmark == 'B2':
        fn, kw = b2_green, {'L': L}
        if crit == 'fixed_sigma_a':
            nsf = b2_critical_nu_sigma_f(H=H, L=L, D=D, sigma_a=sa, beta=beta, lam=lam)
        else:
            nsf = n_trad
            sa = b2_critical_sigma_a(H=H, L=L, D=D, nu_sigma_f=nsf, beta=beta, lam=lam)
    else:
        raise NotImplementedError(f'no closed form for benchmark {benchmark!r} of '
                                  f'{defn["id"]}')
    v = lecture_beta_over_Lambda_v(beta, nsf if v_rule == 'own' else n_trad,
                                   p['beta_over_Lambda'])
    kw.update(H=H, D=D, sigma_a=sa, nu_sigma_f=nsf, beta=beta, lam=lam, v=v, form=form)
    return fn, kw


_CLOSED_FORM_DEFINITIONS = {'lecture8_1g': _lecture_curve}


def _by_id(items, key: str, what: str, where: str) -> dict:
    """The item of `items` whose id is `key`; ValueError naming the known ids."""
    for it in items:
        if it['id'] == key:
            return it
    raise ValueError(f'unknown {what} {key!r} of {where} (known: {[it["id"] for it in items]})')


def _figure(defn: dict, figure_id: str) -> dict:
    return _by_id(defn.get('figures', []), figure_id, 'figure', defn['id'])


def curve_maximum(fig: dict, panel: str, curve: str) -> dict:
    """The tracked digitized stroke maximum of one curve of a figure (its
    ``curve_maxima`` entry: panel, curve, value, unit, visible_columns),
    used by the per_curve_maximum interpretations (TASK-20261003-01 P2,
    reading rule J6). ValueError when the figure has none for it."""
    cm = fig.get('curve_maxima')
    if cm is None:
        raise ValueError(f'figure {fig["id"]} has no curve_maxima')
    for v in cm['values']:
        if v['panel'] == panel and v['curve'] == curve:
            return v
    raise ValueError(f'figure {fig["id"]}: no curve maximum for {panel}/{curve}')


def visible_x(fig: dict, panel: str, curve: str) -> np.ndarray:
    """The plotted x of the raster columns where the curve's stroke was
    visible (the J6 support): x = a*col + b, the panel's x_calibration, over
    the curve's visible_columns runs (first and last column included)."""
    v = curve_maximum(fig, panel, curve)
    cal = fig['curve_maxima']['x_calibration'][panel]
    cols = np.concatenate([np.arange(lo, hi + 1) for lo, hi in v['visible_columns']])
    return cal['a'] * cols + cal['b']


def per_curve_maximum_scale(fig: dict, panel: str, curve: str, model) -> float:
    """Factor of a per_curve_maximum interpretation (reading rule J6,
    TASK-20261003-01 P2): the digitized stroke maximum divided by the model's
    maximum over the curve's visible columns, value/max(model(visible_x)).
    model: a callable of the plotted x returning the (real) model values;
    multiply the model at an anchor by the returned factor."""
    v = curve_maximum(fig, panel, curve)
    return v['value'] / float(np.max(np.asarray(model(visible_x(fig, panel, curve)))))


def figure_model(defn: dict, figure_id: str, settings: dict, panel: str, curve: str, x,
                 omega: float | None = None) -> np.ndarray:
    """|G| of one closed-form curve of a figure (definition as loaded by
    :func:`msrnoise.config.load_benchmark`, its 'definition' entry) at the
    figure's x positions, under an interpretation's settings; ``omega``
    overrides the panel's (e.g. a caption erratum)."""
    if defn['id'] not in _CLOSED_FORM_DEFINITIONS:
        raise NotImplementedError(f'definition {defn["id"]!r} has no closed-form curves')
    fig = _figure(defn, figure_id)
    pan = _by_id(fig['panels'], panel, 'panel', f'figure {figure_id}')
    cur = _by_id(pan['curves'], curve, 'curve', f'figure {figure_id} panel {panel}')
    fn, kw = _CLOSED_FORM_DEFINITIONS[defn['id']](defn, cur['benchmark'], cur['system'],
                                                  settings)
    w = pan['omega']['value'] if omega is None else omega
    return np.abs(fn(x, pan['x0']['value'], w, **kw))


COUNTED_SCALE_CLASSES = ('fixed', 'common')    # per_curve: shape diagnostics, never counted


def figure_verdict(fig: dict, passing: list) -> dict:
    """The reproduction verdicts of a figure from its passing interpretations
    (TASK-20261003-01 P3; owner decisions of 2026-10-06, post-results; the
    card records the original rule), three side by side:

    * final (``reproduced``, ``interpretation``; the verdict of record):
      exactly one passing interpretation whose ``scale_class`` is fixed or
      common (:data:`COUNTED_SCALE_CLASSES`); passing per_curve
      interpretations (a free scale per curve) are shape diagnostics, listed
      in ``shape_diagnostics_passing`` and never counted;
    * nesting (``reproduced_nesting_rule``, ``interpretation_nesting_rule``):
      exactly one passing interpretation relaxes no passing interpretation
      (the declared ``relaxes`` lists; ``most_constrained``);
    * original (``reproduced_original_rule``,
      ``interpretation_original_rule``): exactly one interpretation passes.

    Returns those keys and 'passing', 'counted_passing'."""
    by_id = {i['id']: i for i in fig['interpretations']}
    passing = list(passing)
    pset = set(passing)
    best = [p for p in passing if not (set(by_id[p].get('relaxes', [])) & pset)]
    counted = [p for p in passing if by_id[p]['scale_class'] in COUNTED_SCALE_CLASSES]
    return {'passing': passing,
            'counted_passing': counted,
            'shape_diagnostics_passing': [p for p in passing if p not in counted],
            'reproduced': len(counted) == 1,
            'interpretation': counted[0] if len(counted) == 1 else None,
            'most_constrained': best,
            'reproduced_nesting_rule': len(best) == 1,
            'interpretation_nesting_rule': best[0] if len(best) == 1 else None,
            'reproduced_original_rule': len(passing) == 1,
            'interpretation_original_rule': passing[0] if len(passing) == 1 else None}


def evaluate_figure(defn: dict, figure_id: str, omega_override: dict | None = None) -> dict:
    """Rule T-C on every anchor of a closed-form figure, per preregistered
    interpretation. Returns {'interpretations': {id: {'passed', 'n_pass',
    'n_anchors', 'worst_ratio' (max deviation/allowance, see _tc_ratio),
    'anchors': [...]}},
    and the verdicts of :func:`figure_verdict` ('reproduced' and
    'interpretation': exactly one passing fixed- or common-scale
    interpretation; the nesting and the original rule beside them).
    ``omega_override`` {panel: omega}
    evaluates a panel at another omega (the record of an erratum; the
    verdict then describes that evaluation). ValueError for an unknown
    figure id, a figure without anchors and a figure whose interpretations
    are not Green's-function ones (fig8_02, a static-state figure);
    NotImplementedError for curves without a closed form (finite u, B3)."""
    fig = _figure(defn, figure_id)
    if not fig.get('anchors'):
        raise ValueError(f'figure {figure_id} has no anchors')
    panels = {p['id']: p for p in fig['panels']}
    omega_override = omega_override or {}
    out = {}
    for interp in fig['interpretations']:
        rows = []
        for a in fig['anchors']:
            kind = a.get('kind', 'value')
            if kind != 'value':
                raise NotImplementedError('closed-form figures carry value anchors only')
            model = float(figure_model(defn, figure_id, interp['settings'], a['panel'],
                                       a['curve'], a['x'], omega_override.get(a['panel'])))
            scale = panels[a['panel']]['y_axis']['scale']
            r = tc_check(model, a['value'], a['sigma'], scale=scale, kind=kind)
            rows.append(dict(panel=a['panel'], curve=a['curve'], x=a['x'], anchor=a['value'],
                             sigma=a['sigma'], model=model, **r))
        out[interp['id']] = {
            'passed': all(r['passed'] for r in rows),
            'n_pass': sum(r['passed'] for r in rows), 'n_anchors': len(rows),
            'worst_ratio': max(_tc_ratio(r['deviation'], r['allowance']) for r in rows),
            'anchors': rows}
    passing = [k for k, v in out.items() if v['passed']]
    return dict({'interpretations': out}, **figure_verdict(fig, passing))


# --------------------------------------------------------------- IET book (two groups, u = 0)
#
# I. Pazsit, IET_book, https://github.com/imre-chalmers-se/IET_book, commit
# 4c73e8281f5e2917e8ad6767561d111fe545391c, twogroup_unified.nb (git blob
# c2b6ed20fd3f91a401c745d1f9278b2b60d15027), the companion files of I. Pazsit, H.-N. Tran,
# Z. Elter (eds.), Surveillance and Diagnostics of Next Generation Nuclear Reactors, IET
# (2025), doi:10.1049/PBPO233E (TASK-20261012-01; used with the author's permission,
# relayed by the owner 2026-10-12). Static fuel, two groups, one precursor family
# (eliminated), prompt spectrum chi_p and delayed spectrum chi_d per group, no upscatter,
# centred x in [-a, a], zero flux at x = +-a, D form with +delta (as in the notebook):
#   D1 G_1j'' - Sigma_1(omega) G_1j + N_2(omega) G_2j = delta_1j delta(x - x0),
#   D2 G_2j'' - Sigma_2(omega) G_2j + Sigma_R2(omega) G_1j = delta_2j delta(x - x0)
# (the equations are restated; the notebook defines the solution, In[92]-In[102]). The
# removal sigma_r is the notebook's Sigma_R = SigR1 - Siga1 (In[3]: the Serpent removal
# INF_REMXS minus the absorption, so absorption is not counted twice); the group-2 removal
# is Siga2 (SigR2 unused). Transcribed from the notebook cells, not from any derived script.

def _iet_validate(*, D1, D2, nu_sigma_f1, nu_sigma_f2, sigma_a1, sigma_a2, sigma_r, beta,
                  chi_p1, chi_p2, chi_d1, chi_d2, **positive) -> None:
    """The IET input rules: D_g (and lam, v_g, a where given) finite and > 0; cross
    sections and spectra finite and >= 0; beta in [0, 1). No spectrum-sum rule: the
    notebook's spectra are used as given (the caller owns any normalization)."""
    _finite_positive(D1=D1, D2=D2, **positive)
    _finite_nonnegative(nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2, sigma_a1=sigma_a1,
                        sigma_a2=sigma_a2, sigma_r=sigma_r, chi_p1=chi_p1, chi_p2=chi_p2,
                        chi_d1=chi_d1, chi_d2=chi_d2)
    _check_beta(beta)


def _iet_terms(chi1, chi2, s1, s2, *, nu_sigma_f1, nu_sigma_f2, sigma_a1, sigma_a2, sigma_r):
    """In[86] (In[28] with s_g = 0 and the static spectra): Sigma_1, Sigma_2, Sigma_R2, N_2
    for the spectra chi_g and the terms s_g = i omega/v_g."""
    S1 = sigma_a1 + s1 + sigma_r - chi1 * nu_sigma_f1
    S2 = sigma_a2 + s2 - chi2 * nu_sigma_f2
    SR2 = sigma_r + chi2 * nu_sigma_f1
    N2 = chi1 * nu_sigma_f2
    return S1, S2, SR2, N2


def _iet_root_pair(S1, S2, SR2, N2, D1, D2):
    """In[92]: mu^2 = -S/2 + sqrt(S^2/4 - P), nu^2 = S/2 + sqrt(S^2/4 - P), S = Sigma_1/D1
    + Sigma_2/D2, P = (Sigma_1 Sigma_2 - Sigma_R2 N_2)/(D1 D2) (the notebook's
    (1/2) sqrt(S^2 + 4 (Sigma_R2 N_2 - Sigma_1 Sigma_2)/(D1 D2)); principal square root).
    The root formed without cancellation is computed directly and the other from
    mu^2 nu^2 = -P (Vieta), as :func:`b5_roots`."""
    S = S1 / D1 + S2 / D2
    P = (S1 * S2 - SR2 * N2) / (D1 * D2)
    r = np.sqrt(np.asarray(S * S / 4 - P, dtype=complex))
    nu_direct = (np.conj(S) * r).real >= 0          # S/2 + r without cancellation
    with np.errstate(divide='ignore', invalid='ignore'):
        nu2 = np.where(nu_direct, S / 2 + r, -P / (-S / 2 + r))
        mu2 = np.where(nu_direct, -P / (S / 2 + r), -S / 2 + r)
    return mu2, nu2


def iet_cross_sections(omega, *, D1, D2, nu_sigma_f1, nu_sigma_f2, sigma_a1, sigma_a2,
                       sigma_r, beta, lam, v1, v2, chi_p1, chi_p2, chi_d1, chi_d2):
    """IET notebook In[86] (exp(+i omega t), + i omega/v_g):
        chi_g(omega) = (1 - beta) chi_p,g + beta lambda/(lambda + i omega) chi_d,g,
        Sigma_1(omega) = Sigma_a1 + i omega/v1 + Sigma_R - chi_1(omega) nu_sigma_f1,
        Sigma_2(omega) = Sigma_a2 + i omega/v2 - chi_2(omega) nu_sigma_f2,
        Sigma_R2(omega) = Sigma_R + chi_2(omega) nu_sigma_f1  (1 -> 2: down-scatter plus
                          fast fission born thermal),
        N_2(omega) = chi_1(omega) nu_sigma_f2              (2 -> 1: thermal fission born
                          fast).
    sigma_r is the notebook's Sigma_R = SigR1 - Siga1 (removal minus absorption, In[3]).
    Returns (Sigma_1, Sigma_2, Sigma_R2, N_2), complex, shaped as omega. Inputs: D_g, lam,
    v_g finite and > 0 (D_g validated, not used); cross sections and spectra finite and
    >= 0; beta in [0, 1); no spectrum-sum rule."""
    _iet_validate(D1=D1, D2=D2, nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
                  sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r, beta=beta,
                  chi_p1=chi_p1, chi_p2=chi_p2, chi_d1=chi_d1, chi_d2=chi_d2,
                  lam=lam, v1=v1, v2=v2)
    s = 1j * _omega(omega)
    delayed = beta * lam / (s + lam)
    chi1 = chi_p1 * (1 - beta) + delayed * chi_d1
    chi2 = chi_p2 * (1 - beta) + delayed * chi_d2
    return _iet_terms(chi1, chi2, s / v1, s / v2, nu_sigma_f1=nu_sigma_f1,
                      nu_sigma_f2=nu_sigma_f2, sigma_a1=sigma_a1, sigma_a2=sigma_a2,
                      sigma_r=sigma_r)


def iet_roots(omega, **xs):
    """IET notebook In[92]: the squared roots (mu^2, nu^2) of
    (d^2 + mu^2)(d^2 - nu^2) = det(L)/(D1 D2), L = [[D1 d^2 - Sigma_1, N_2],
    [Sigma_R2, D2 d^2 - Sigma_2]]:
        mu^2 = -S/2 + sqrt(S^2/4 - P),  nu^2 = S/2 + sqrt(S^2/4 - P),
    S = Sigma_1/D1 + Sigma_2/D2, P = (Sigma_1 Sigma_2 - Sigma_R2 N_2)/(D1 D2) (principal
    square root, as printed), Vieta-stable as :func:`b5_roots`. At omega = 0, mu^2 is the
    material buckling B_m^2 of In[28]. Keyword arguments as :func:`iet_cross_sections`."""
    S1, S2, SR2, N2 = iet_cross_sections(omega, **xs)
    return _iet_root_pair(S1, S2, SR2, N2, xs['D1'], xs['D2'])


def iet_green_matrix(x, x0, omega, *, a: float, D1: float, D2: float, nu_sigma_f1: float,
                     nu_sigma_f2: float, sigma_a1: float, sigma_a2: float, sigma_r: float,
                     beta: float, lam: float, v1: float, v2: float, chi_p1: float,
                     chi_p2: float, chi_d1: float, chi_d2: float, form: str) -> np.ndarray:
    """IET two-group static-fuel Green's matrix with prompt and delayed spectra, zero flux
    at x = +-a (notebook In[92]-In[102]; cross sections In[86], :func:`iet_cross_sections`):
        c_mu = (Sigma_1 + D1 mu^2)/N_2,  c_nu = (Sigma_1 - D1 nu^2)/N_2         (In[97]),
        g_mu = sin mu(a + x<) sin mu(a - x>),  g_nu = sinh nu(a + x<) sinh nu(a - x>) (In[95]),
        A_mu1 = c_nu N_2/(D1^2 mu sin(2 mu a)(mu^2 + nu^2)),
        A_nu1 = -c_mu N_2/(D1^2 nu sinh(2 nu a)(mu^2 + nu^2)),
        A_mu2 = -N_2/(D1 D2 mu sin(2 mu a)(mu^2 + nu^2)),
        A_nu2 = N_2/(D1 D2 nu sinh(2 nu a)(mu^2 + nu^2))                         (In[98]),
        G11 = A_mu1 g_mu + A_nu1 g_nu,  G21 = c_mu A_mu1 g_mu + c_nu A_nu1 g_nu,
        G12 = A_mu2 g_mu + A_nu2 g_nu,  G22 = c_mu A_mu2 g_mu + c_nu A_nu2 g_nu   (In[102]),
    mu^2, nu^2 of :func:`iet_roots` (x< = min(x, x0), x> = max(x, x0)). G[..., i, j] is
    the response in group i+1 to a unit source in group j+1 of
        D1 G_1j'' - Sigma_1 G_1j + N_2 G_2j = delta_1j delta(x - x0),
        D2 G_2j'' - Sigma_2 G_2j + Sigma_R2 G_1j = delta_2j delta(x - x0)
    (``form='D'``, as in the notebook: D_j [G_jj'] = 1 at x0); ``form='grad2'`` returns
    G[i, j] D_j (each row divided by its D). The msrnoise response to a unit point source
    density in group j at x0 is -G_D[:, j] (module Conventions); the notebook plots
    ArgDeg[-G] (In[120]: Arg[z] 180/pi). Evaluated overflow-free:
    g_mu/(mu sin 2 mu a) and g_nu/(nu sinh 2 nu a) are :func:`_sinh_ratio` at k = i mu and
    k = nu with z = x + a, H = 2a. With chi_p = chi_d = (1, 0) this equals
    :func:`b5_green_matrix` at z = x + a, z0 = x0 + a, H = 2a. x, x0 centred in [-a, a];
    broadcast with omega; result shape broadcast + (2, 2). ValueError for inputs outside
    the rules of :func:`iet_cross_sections`, a <= 0, x or x0 outside [-a, a], and N_2 = 0
    (nu_sigma_f2 = 0, or no neutron born fast: c_mu and c_nu divide by N_2)."""
    _check_form(form)
    _finite_positive(a=a)
    xs = dict(D1=D1, D2=D2, nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
              sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r, beta=beta, lam=lam,
              v1=v1, v2=v2, chi_p1=chi_p1, chi_p2=chi_p2, chi_d1=chi_d1, chi_d2=chi_d2)
    x = _positions(x, -a, a, 'x')
    x0 = _positions(x0, -a, a, 'x0')
    S1, S2, SR2, N2 = iet_cross_sections(omega, **xs)
    if np.any(N2 == 0):
        raise ValueError('N_2(omega) = chi_1(omega) nu_sigma_f2 is 0: the notebook\'s '
                         'Green\'s matrix divides by it (c_mu, c_nu of In[97]); it needs '
                         'nu_sigma_f2 > 0 and neutrons born fast (chi_p1 > 0, or beta > 0 '
                         'and chi_d1 > 0)')
    mu2, nu2 = _iet_root_pair(S1, S2, SR2, N2, D1, D2)
    S1, N2, mu2, nu2, x, x0 = np.broadcast_arrays(S1, N2, mu2, nu2, x, x0)
    H = 2 * a
    zlo, zhi = np.minimum(x, x0) + a, np.maximum(x, x0) + a
    h_mu = _sinh_ratio(1j * np.sqrt(mu2), zlo, zhi, H)      # g_mu/(mu sin 2 mu a)
    h_nu = _sinh_ratio(np.sqrt(nu2), zlo, zhi, H)           # g_nu/(nu sinh 2 nu a)
    c_mu = (S1 + D1 * mu2) / N2
    c_nu = (S1 - D1 * nu2) / N2
    w = mu2 + nu2
    A_mu1 = c_nu * N2 / (D1 ** 2 * w)                       # times h_mu: A_mu1 g_mu
    A_nu1 = -c_mu * N2 / (D1 ** 2 * w)                      # times h_nu: A_nu1 g_nu
    A_mu2 = -N2 / (D1 * D2 * w)
    A_nu2 = N2 / (D1 * D2 * w)
    G = np.empty(h_mu.shape + (2, 2), dtype=complex)
    G[..., 0, 0] = A_mu1 * h_mu + A_nu1 * h_nu
    G[..., 1, 0] = c_mu * A_mu1 * h_mu + c_nu * A_nu1 * h_nu
    G[..., 0, 1] = A_mu2 * h_mu + A_nu2 * h_nu
    G[..., 1, 1] = c_mu * A_mu2 * h_mu + c_nu * A_nu2 * h_nu
    if form == 'grad2':
        G = G * np.array([D1, D2])
    return G


def iet_collapse(*, a: float, D1: float, D2: float, nu_sigma_f1: float, nu_sigma_f2: float,
                 sigma_a1: float, sigma_a2: float, sigma_r: float, beta: float,
                 chi_p1: float, chi_p2: float, chi_d1: float, chi_d2: float) -> dict:
    """IET notebook 3-D -> 1-D collapse (In[28], In[75]-In[76]): the slab of half-width a
    is made critical by a common buckling correction of the absorption,
        B2diff = B_m^2 - (pi/(2a))^2,  Sigma_a,g <- Sigma_a,g + D_g B2diff  (g = 1, 2),
    B_m^2 the material buckling of In[28] with the static spectra of In[18],
    chi_g = (1 - beta) chi_p,g + beta chi_d,g:
        B_m^2 = -S/2 + (1/2) sqrt(S^2 + 4 (chi_1 nu_sigma_f2 Sigma_R2 - Sigma_1 Sigma_2)/(D1 D2)),
    S = Sigma_1/D1 + Sigma_2/D2, Sigma_1 = Sigma_a1 + Sigma_R - chi_1 nu_sigma_f1,
    Sigma_2 = Sigma_a2 - chi_2 nu_sigma_f2, Sigma_R2 = Sigma_R + chi_2 nu_sigma_f1
    (the omega = 0 root mu^2 of :func:`iet_roots`, Vieta-stable). Adding D_g B2diff to both
    groups shifts both squared roots by B2diff, so the collapsed slab's mu^2(0) is
    (pi/(2a))^2. B2diff may be negative (absorption removed). Returns {'sigma_a1',
    'sigma_a2' (collapsed), 'B2_material', 'B2diff'}; the other inputs are unchanged.
    Input rules as :func:`iet_cross_sections` and a > 0; ValueError if a collapsed
    Sigma_a is negative or B_m^2 is not real."""
    _iet_validate(D1=D1, D2=D2, nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
                  sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r, beta=beta,
                  chi_p1=chi_p1, chi_p2=chi_p2, chi_d1=chi_d1, chi_d2=chi_d2, a=a)
    chi1 = (1 - beta) * chi_p1 + beta * chi_d1
    chi2 = (1 - beta) * chi_p2 + beta * chi_d2
    S1, S2, SR2, N2 = _iet_terms(chi1, chi2, 0.0, 0.0, nu_sigma_f1=nu_sigma_f1,
                                 nu_sigma_f2=nu_sigma_f2, sigma_a1=sigma_a1,
                                 sigma_a2=sigma_a2, sigma_r=sigma_r)
    mu2 = complex(_iet_root_pair(S1, S2, SR2, N2, D1, D2)[0])
    if mu2.imag != 0 or not math.isfinite(mu2.real):
        raise ValueError(f'the material buckling is not real (got {mu2!r})')
    B2m = mu2.real
    B2diff = B2m - (math.pi / (2 * a)) ** 2
    sa1 = sigma_a1 + D1 * B2diff
    sa2 = sigma_a2 + D2 * B2diff
    if sa1 < 0 or sa2 < 0:
        raise ValueError(f'the collapse to half-width a = {a!r} gives a negative absorption '
                         f'(sigma_a1 = {sa1!r}, sigma_a2 = {sa2!r}; B2diff = {B2diff!r})')
    return {'sigma_a1': sa1, 'sigma_a2': sa2, 'B2_material': B2m, 'B2diff': B2diff}


def iet_kinf(*, nu_sigma_f1: float, nu_sigma_f2: float, sigma_a1: float, sigma_a2: float,
             sigma_r: float, beta: float, chi_p1: float, chi_p2: float, chi_d1: float,
             chi_d2: float) -> float:
    """IET notebook In[28] (a diagnostic, printed before and after the collapse, In[79]):
        k_inf = (chi_1 nu_sigma_f1 Sigma_a2 + chi_2 nu_sigma_f2 Sigma_a1 + nu_sigma_f2 Sigma_R)
                / (Sigma_a2 (Sigma_a1 + Sigma_R)),
    chi_g = (1 - beta) chi_p,g + beta chi_d,g (In[18]). As printed: the infinite-medium
    eigenvalue when chi_1 + chi_2 = 1 (its third term is (chi_1 + chi_2) nu_sigma_f2
    Sigma_R in general). Cross sections and spectra finite and >= 0, beta in [0, 1);
    ValueError if Sigma_a2 (Sigma_a1 + Sigma_R) = 0."""
    _finite_nonnegative(nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2, sigma_a1=sigma_a1,
                        sigma_a2=sigma_a2, sigma_r=sigma_r, chi_p1=chi_p1, chi_p2=chi_p2,
                        chi_d1=chi_d1, chi_d2=chi_d2)
    _check_beta(beta)
    den = sigma_a2 * (sigma_a1 + sigma_r)
    if den == 0:
        raise ValueError('k_inf needs sigma_a2 > 0 and sigma_a1 + sigma_r > 0')
    chi1 = (1 - beta) * chi_p1 + beta * chi_d1
    chi2 = (1 - beta) * chi_p2 + beta * chi_d2
    return float((chi1 * nu_sigma_f1 * sigma_a2 + chi2 * nu_sigma_f2 * sigma_a1
                  + nu_sigma_f2 * sigma_r) / den)


# IET book (lit:in/PBPO233E.pdf, the owner's copy; card TASK-20261012-01 P5a, addendum B13 and
# OQ-18): the static flux ratio c_mu and the weights alpha of the propagation adjoints
#   Psi_1 = alpha_1 G11 + alpha_2 G12            ((2.104) p. 37, (2.162) p. 66),
#   Psi_2 = alpha_1 G21 + alpha_2 G22            ((2.105) p. 37; (2.163) p. 66 prints
#                                                 alpha_2 G12 for alpha_2 G22),
# with the book's rules per core type: (2.159) p. 65 (absorption and removal perturbed: SFR,
# LFR SMR), (3.1)-(3.3) p. 133 (absorption and fission: MSDR), (4.1)-(4.3) pp. 156-157
# (absorption, fission and removal: MSFR), (4.8)-(4.9) pp. 170-171 (absorption only: FHR),
# and the removal adjoints alpha = (1, -1) ((2.164) p. 66; the LWRs and the BWR). The
# equations are restated in msrnoise notation; no text of the book is copied.

IET_ALPHA_RULES = ('eq2.159', 'eq3.2', 'eq4.2', 'eq4.8', 'removal')
IET_PSI2_RULES = ('eq2.105', 'eq2.163')


def _iet_static_parts(*, D1, D2, nu_sigma_f1, nu_sigma_f2, sigma_a1, sigma_a2, sigma_r, beta,
                      chi_p1, chi_p2, chi_d1, chi_d2):
    """The static spectra chi_g = (1 - beta) chi_p,g + beta chi_d,g (In[18]) and the
    omega = 0 root mu^2 (In[28], Vieta-stable) of a set, with (Sigma_1, N_2)."""
    _iet_validate(D1=D1, D2=D2, nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
                  sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r, beta=beta,
                  chi_p1=chi_p1, chi_p2=chi_p2, chi_d1=chi_d1, chi_d2=chi_d2)
    chi1 = (1 - beta) * chi_p1 + beta * chi_d1
    chi2 = (1 - beta) * chi_p2 + beta * chi_d2
    S1, S2, SR2, N2 = _iet_terms(chi1, chi2, 0.0, 0.0, nu_sigma_f1=nu_sigma_f1,
                                 nu_sigma_f2=nu_sigma_f2, sigma_a1=sigma_a1,
                                 sigma_a2=sigma_a2, sigma_r=sigma_r)
    mu2 = complex(_iet_root_pair(S1, S2, SR2, N2, D1, D2)[0])
    if mu2.imag != 0 or not math.isfinite(mu2.real):
        raise ValueError(f'the material buckling is not real (got {mu2!r})')
    return chi1, chi2, S1, N2, mu2.real


def iet_material_buckling(**xs) -> float:
    """The material buckling B_m^2 (1/cm^2) of a static set: the omega = 0 root mu^2 with the
    static spectra (In[28]; the B2_material of :func:`iet_collapse`). Keyword arguments as
    :func:`iet_collapse` without ``a``."""
    return _iet_static_parts(**xs)[4]


def iet_critical_half_width(**xs) -> float:
    """The critical half-width a_c = pi/(2 sqrt(B_m^2)) (cm) of a static set, the bare slab
    for which the set is critical without a collapse (twogroup.nb In[207]: H = pi/B, a =
    H/2; BKP 1979 BWR: H = 368.01680180719 cm). ValueError when B_m^2 <= 0 (no critical
    width). Keyword arguments as :func:`iet_collapse` without ``a``."""
    B2 = iet_material_buckling(**xs)
    if not B2 > 0:
        raise ValueError(f'no critical half-width: the material buckling is {B2!r} <= 0')
    return math.pi / (2 * math.sqrt(B2))


def iet_static_c_mu(**xs) -> float:
    """The static flux ratio phi_2/phi_1 of the fundamental mode, the omega = 0 c_mu of In[97]:
        c_mu = (Sigma_1 + D1 mu^2)/N_2 = (Sigma_1 + D1 B^2)/(chi_1 nu_sigma_f2),
    Sigma_1 = Sigma_a1 + Sigma_R - chi_1 nu_sigma_f1, the static spectra (In[18]) and
    B^2 = mu^2(0) of the set as given (a collapsed set: B^2 = (pi/(2a))^2). The book's
    alpha rules use it ((2.157), (2.159), (3.2)-(3.3), (4.2)-(4.3), (4.9)). Keyword
    arguments as :func:`iet_collapse` without ``a``; ValueError when N_2 = 0."""
    chi1, chi2, S1, N2, mu2 = _iet_static_parts(**xs)
    if N2 == 0:
        raise ValueError('c_mu divides by N_2 = chi_1 nu_sigma_f2 = 0')
    return float((S1 + xs['D1'] * mu2) / N2)


def iet_alpha(rule: str, *, D1: float, D2: float, nu_sigma_f1: float, nu_sigma_f2: float,
              sigma_a1: float, sigma_a2: float, sigma_r: float, beta: float, chi_p1: float,
              chi_p2: float, chi_d1: float, chi_d2: float) -> tuple[float, float]:
    """The weights (alpha_1, alpha_2) of the propagation adjoints by the book's rule for the
    core type (the set as given, e.g. axially collapsed; c_mu = :func:`iet_static_c_mu`;
    Sigma_R the removal minus absorption; chi_g the static spectra):
      'eq2.159' (2.159) p. 65: S = Sa1 + Sa2 + SR; alpha_1 = (Sa1 + SR)/S,
                alpha_2 = (c_mu Sa2 - SR)/S;
      'eq3.2'   (3.1)-(3.3) p. 133: T = Sa1 + Sa2 + nSf1 + nSf2;
                alpha_1 = (Sa1 - nSf1 - c_mu nSf2)/T, alpha_2 = c_mu Sa2/T;
      'eq4.2'   (4.1)-(4.3) pp. 156-157: T = Sa1 + Sa2 + nSf1 + nSf2 + SR, F = nSf1 +
                c_mu nSf2; alpha_1 = (Sa1 + SR - chi_1 F)/T,
                alpha_2 = (-SR - chi_2 F + c_mu Sa2)/T;
      'eq4.8'   (4.8)-(4.9) pp. 170-171: alpha_1 = Sa1/(Sa1 + Sa2),
                alpha_2 = c_mu Sa2/(Sa1 + Sa2);
      'removal' (2.164) p. 66: (1, -1).
    The book neglects the frequency dependence of chi and of the fission terms (p. 134,
    p. 157): static values. ValueError for an unknown rule or a zero denominator."""
    if rule not in IET_ALPHA_RULES:
        raise ValueError(f'alpha rule must be one of {IET_ALPHA_RULES} (got {rule!r})')
    if rule == 'removal':
        return 1.0, -1.0
    xs = dict(D1=D1, D2=D2, nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
              sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r, beta=beta, chi_p1=chi_p1,
              chi_p2=chi_p2, chi_d1=chi_d1, chi_d2=chi_d2)
    chi1, chi2, S1, N2, mu2 = _iet_static_parts(**xs)
    if N2 == 0:
        raise ValueError('c_mu divides by N_2 = chi_1 nu_sigma_f2 = 0')
    c = (S1 + D1 * mu2) / N2
    sa1, sa2, sr, f1, f2 = sigma_a1, sigma_a2, sigma_r, nu_sigma_f1, nu_sigma_f2
    if rule == 'eq2.159':
        den, a1, a2 = sa1 + sa2 + sr, sa1 + sr, c * sa2 - sr
    elif rule == 'eq3.2':
        den, a1, a2 = sa1 + sa2 + f1 + f2, sa1 - f1 - c * f2, c * sa2
    elif rule == 'eq4.2':
        F = f1 + c * f2
        den, a1, a2 = sa1 + sa2 + f1 + f2 + sr, sa1 + sr - chi1 * F, -sr - chi2 * F + c * sa2
    else:                                                   # 'eq4.8'
        den, a1, a2 = sa1 + sa2, sa1, c * sa2
    if den == 0:
        raise ValueError(f'alpha rule {rule}: the normalization is 0')
    return float(a1 / den), float(a2 / den)


def iet_psi(G, alpha, *, psi2_rule: str = 'eq2.105') -> np.ndarray:
    """The propagation adjoints (Psi_1, Psi_2) from a Green's matrix G[..., i, j] (either
    form; grad2 gives alpha_1 D1 G_i1 + alpha_2 D2 G_i2) and weights alpha:
        Psi_1 = alpha_1 G11 + alpha_2 G12                    ((2.104), (2.162)),
        Psi_2 = alpha_1 G21 + alpha_2 G22   ('eq2.105', (2.105)), or
        Psi_2 = alpha_1 G21 + alpha_2 G12   ('eq2.163', (2.163) as printed).
    Returns shape G.shape[:-2] + (2,)."""
    if psi2_rule not in IET_PSI2_RULES:
        raise ValueError(f'psi2_rule must be one of {IET_PSI2_RULES} (got {psi2_rule!r})')
    G = np.asarray(G)
    a1, a2 = float(alpha[0]), float(alpha[1])
    out = np.empty(G.shape[:-2] + (2,), dtype=complex)
    out[..., 0] = a1 * G[..., 0, 0] + a2 * G[..., 0, 1]
    out[..., 1] = a1 * G[..., 1, 0] + a2 * (G[..., 1, 1] if psi2_rule == 'eq2.105'
                                            else G[..., 0, 1])
    return out


# --------------------------------------------------------------- finite-u two-group (TASK-20261018-01 P2)
#
# Moving-fuel (finite velocity) two-group neutron-noise Green's function for a
# fast MSR slab. State (phi_1, J_1, phi_2, J_2, C) with J_g = D_g phi_g' and
# one precursor family (delayed fraction beta, delayed spectrum chi_d, decay
# lambda), prompt spectrum chi_p, fuel speed u. Zero flux at x = +-a. D form,
# L G = I delta: the msrnoise response to a unit source is -G (Conventions).
# exp(+i omega t). u = 0 delegates to :func:`iet_green_matrix` (static limit);
# u -> infinity approaches msrnoise.uinf.
#
# Multiple shooting (TASK-20261018-01 F1, REV-abbaeb1-05): one propagator over
# the whole slab (until F1) amplifies roundoff like exp(rate 2a) and returned
# finite, wrong matrices without an error from about a = 50-75 cm on the probed
# media. The slab is cut at x0 and into segments that span at most
# FU_MS_GROWTH e-folds of the forward march (and at most FU_MS_SEG cm); a
# second layout with every segment halved gives the determinacy estimate, and
# a matrix whose estimate exceeds FU_NULL_TOL is refused. The constants are
# the values of flowing's _MS_SEG, _MS_GROWTH, _MS_MAX_SEGS, _NULL_TOL,
# _NULL_EST_FACTOR and _SPECTRUM_TOL, restated here and not imported (this
# module imports no solver).
FU_MS_SEG = 10.0            # cm: the longest segment
FU_MS_GROWTH = 6.0          # e-folds of the fastest growing mode per segment
FU_MS_MAX_SEGS = 20000      # segments of the refined (determinacy) layout
FU_NULL_TOL = 1.0e-3        # refusal threshold of the determinacy estimate
FU_EST_FACTOR = 1.25        # estimate = factor x the refine-2 difference
FU_SPECTRUM_TOL = 1.0e-12   # |chi_1 + chi_2 - 1| of the prompt and delayed spectra


def _fu_matrix(p: dict, omega: float) -> np.ndarray:
    s = 1j * float(omega)
    D1, D2 = p['D1'], p['D2']
    v1, v2 = p['v1'], p['v2']
    sa1, sa2 = p['sigma_a1'], p['sigma_a2']
    sr = p['sigma_r']
    nsf1, nsf2 = p['nu_sigma_f1'], p['nu_sigma_f2']
    beta = p['beta']
    chi_p1, chi_p2 = p['chi_p1'], p['chi_p2']
    chi_d1, chi_d2 = p['chi_d1'], p['chi_d2']
    lam = p['lam']
    u = p['u']
    pf = 1.0 - beta
    M = np.zeros((5, 5), dtype=complex)
    M[0, 1] = 1.0 / D1
    M[1, 0] = s / v1 + sa1 + sr - chi_p1 * pf * nsf1
    M[1, 2] = -chi_p1 * pf * nsf2
    M[1, 4] = -lam * chi_d1
    M[2, 3] = 1.0 / D2
    M[3, 0] = -sr - chi_p2 * pf * nsf1
    M[3, 2] = s / v2 + sa2 - chi_p2 * pf * nsf2
    M[3, 4] = -lam * chi_d2
    M[4, 0] = beta * nsf1 / u
    M[4, 2] = beta * nsf2 / u
    M[4, 4] = -(lam + s) / u
    return M


def _fu_check_spectrum(name: str, c1: float, c2: float) -> None:
    """A two-group spectrum (finite, >= 0 checked by the caller): |c1 + c2 - 1| <=
    FU_SPECTRUM_TOL (flowing._chi_prompt_spectrum's rule, also its delayed chi)."""
    if not abs(c1 + c2 - 1.0) <= FU_SPECTRUM_TOL:
        raise ValueError(f'{name} = ({c1!r}, {c2!r}) is not a spectrum: two finite, '
                         f'nonnegative values summing to 1 (within {FU_SPECTRUM_TOL:.0e}), '
                         'e.g. (1.0, 0.0) with every neutron born fast')


def _fu_rate(p: dict, omega: float) -> float:
    """Growth rate of the forward march, max(0, max Re eig(M)) (1/cm): across a
    segment of length h a mode grows by at most exp(rate h). A forward-decaying
    mode (the slow fuel's precursor mode, eigenvalue ~ -(lam + i omega)/u) does
    not amplify roundoff in a segment transfer, so it does not shorten the
    segments (the rule of :func:`_msr_segments`; flowing._ms_layout takes
    max|Re eig|, the same for the +- pairs of diffusion modes). The eigenvalues
    are those of the pencil (B, E) (QZ): B = M with the precursor row in its
    conservative form u C' = beta (nu_sigma_f1 phi_1 + nu_sigma_f2 phi_2)
    - (lam + i omega) C divided by max(1, u), E = diag(1, 1, 1, 1, u/max(1, u)):
    the eigenvalues of M, but neither a slow fuel's entries ~1/u (a plain eig(M)
    gave 7.5e+3 /cm at u = 1e-30 cm/s on a medium of rate 0.34 /cm) nor a fast
    fuel's E entry u (the unscaled pencil gave 2.9e+16 /cm at u = 1e18 cm/s)
    pollute the flux modes'; infinite eigenvalues (u underflowing against lam)
    are dropped."""
    s = 1.0 / max(1.0, p['u'])
    B = _fu_matrix(dict(p, u=1.0), omega)
    B[4, :] *= s
    E = np.diag(np.array([1.0, 1.0, 1.0, 1.0, p['u'] * s], dtype=complex))
    with np.errstate(all='ignore'):
        ev = la.eigvals(B, E)
    ev = ev[np.isfinite(ev)]
    return max(0.0, float(ev.real.max())) if ev.size else 0.0


def _fu_layout(a: float, x0: float, rate: float, refine: int) -> list:
    """Pieces [-a, x0] and [x0, a] (zero-length pieces dropped), each cut into
    refine * max(1, ceil(length/cap)) equal segments, cap = FU_MS_SEG if
    rate FU_MS_SEG <= FU_MS_GROWTH, else FU_MS_GROWTH/rate (flowing._ms_layout's
    rule). Returns [(lo, hi, k, h)] per piece."""
    cap = FU_MS_SEG if rate * FU_MS_SEG <= FU_MS_GROWTH else FU_MS_GROWTH / rate
    pieces = []
    for lo, hi in ((-a, x0), (x0, a)):
        if hi > lo:
            k = refine * max(1, math.ceil((hi - lo) / cap))
            pieces.append((lo, hi, k, (hi - lo) / k))
    return pieces


def _fu_loop_gap(p: dict, omega: float) -> complex:
    """g = 1 - h, h = r exp(-(lam + i omega) loop_length/u) the loop transfer of the
    inlet row C(-a) = h C(a) (h = 0, g = 1: open inlet), without cancellation:
    g = (1 - r) - r expm1(-(lam + i omega) loop_length/u)."""
    if p['loop_length'] is None:
        return 1.0 + 0.0j
    tau = p['loop_length'] / p['u']
    r = p['r']
    return (1.0 - r) - r * np.expm1(-(p['lam'] + 1j * float(omega)) * tau)


def _fu_transfer(M: np.ndarray, h: float):
    """(E, d) of one segment: E = expm(M h) and d = (E - I)[4, 4], the change of the
    precursor's self-transfer, without cancellation: the augmented exponential
    expm([[M, e_C], [0, 0]] h) = [[E, p], [0, 1]], p = int_0^h expm(M t) e_C dt,
    and E - I = M int_0^h expm(M t) dt, so d = M[4, :] p."""
    W = np.zeros((6, 6), dtype=complex)
    W[:5, :5] = M
    W[4, 5] = 1.0
    X = la.expm(W * h)
    return X[:5, :5], complex(M[4, :] @ X[:5, 5])


def _fu_nodes(M: np.ndarray, gap: complex, pieces: list, x0: float):
    """Node states of the multiple-shooting system for the two D-form sources.
    Unknowns Y_0..Y_N at the nodes from x = -a, each (phi_1, J_1, phi_2, J_2,
    delta, z): z = C(a), carried as a constant (z' = 0), and the precursor
    deficit delta = z - C, so that the circuit's small loss 1 - h exp(-(lam + i
    omega) 2a/u) (a fast fuel in a closed circuit) is a sum of small terms
    computed without cancellation: the inlet gap g = 1 - h (:func:`_fu_loop_gap`)
    and each segment's d = (E - I)[4, 4] (:func:`_fu_transfer`). With C itself
    as the unknown the loss is the difference of 1 and a product of rounded
    near-1 transfers, and its error grows with the segment count (shipped
    medium, u = 1e9 cm/s, 10 segments: 1.4e-10 of the flux). The node at x0
    holds the state after the jump. Rows: phi_1(Y_0) = phi_2(Y_0) = 0,
    delta(Y_0) - g z(Y_0) = 0 (the inlet C(-a) = h C(a)); Y_{k+1} - T_k Y_k =
    e_{J_j} on the transition
    into the node at x0 (zero elsewhere), T_k the segment's E = expm(M h) in
    these variables (C = z - delta); phi_1(Y_N) = phi_2(Y_N) = delta(Y_N) = 0.
    The system is banded (7 sub-, 3 superdiagonals) and solved by LU with partial
    pivoting (LAPACK gbsv, natural order; scipy's splu with its fill-reducing
    column order lost four digits of C on a closed circuit). The delta rows are
    scaled by R, a power of two (exact) at least 1024 times the largest |E| entry,
    so that partial pivoting eliminates each delta by its own row: a flux row as
    the pivot of a delta column (its entry E[g, 4] is O(1)) adds O(eps) to the
    delta rows' small entries, i.e. eps/loss to C (3.4e-9 of the flux on the
    shipped medium at u = 1e9 cm/s, against 9e-15 with R). The jump changes J
    only, so the face rows hold also when x0 is a face (x0 = -a: no transition
    carries it, the response is zero). Returns (Y (N + 1, 5, 2) in the state
    (phi_1, J_1, phi_2, J_2, C), or None if exactly singular or a transfer is not
    finite; the per-piece E; the node index j0 of x0)."""
    trans, blocks = [], []
    for (_, _, _, hp) in pieces:
        E, d = _fu_transfer(M, hp)
        T = np.zeros((6, 6), dtype=complex)
        T[:4, :4] = E[:4, :4]
        T[:4, 4] = -E[:4, 4]                  # f <- C = z - delta
        T[:4, 5] = E[:4, 4]
        T[4, :4] = -E[4, :4]                  # delta' = z - C'
        T[4, 4] = E[4, 4]
        T[4, 5] = -d                          # (1 - E_CC) z
        T[5, 5] = 1.0
        trans.append(E)
        blocks.append(T)
    seg = np.concatenate([np.broadcast_to(t, (k, 6, 6))
                          for t, (_, _, k, _) in zip(blocks, pieces)])
    N = seg.shape[0]
    j0 = pieces[0][2] if pieces[0][0] < x0 else 0
    size = 6 * (N + 1)
    kl, ku = 7, 3
    ab = np.zeros((kl + ku + 1, size), dtype=complex)

    def put(rows, cols, vals):
        ab[ku + rows - cols, cols] = vals

    emax = max(float(np.abs(E).max()) for E in trans)
    if not math.isfinite(emax):             # an overflowing transfer: no state
        return None, trans, j0
    R = 2.0 ** math.ceil(math.log2(1024.0 * max(1.0, emax)))
    last = 6 * N
    put(np.array([0, 1, 2, 2]), np.array([0, 2, 4, 5]), np.array([1.0, 1.0, R, -gap * R]))
    put(np.array([last + 3, last + 4, last + 5]), np.array([last, last + 2, last + 4]),
        np.array([1.0, 1.0, R]))
    k = np.arange(N)[:, None, None]
    m = np.arange(6)[None, :, None]
    ll = np.arange(6)[None, None, :]
    nz = np.ones((6, 6), dtype=bool)
    nz[5, :5] = False                         # z_{k+1} = z_k only
    scale = np.ones(6)
    scale[4] = R                              # the delta rows
    rows = np.broadcast_to(3 + 6 * k + m, (N, 6, 6))[:, nz]
    cols = np.broadcast_to(6 * k + ll, (N, 6, 6))[:, nz]
    put(rows, cols, (-seg * scale[None, :, None])[:, nz])
    k6 = np.arange(N)[:, None]
    m6 = np.arange(6)[None, :]
    put(3 + 6 * k6 + m6, 6 * (k6 + 1) + m6, np.broadcast_to(scale, (N, 6)))  # Y_{k+1}
    rhs = np.zeros((size, 2), dtype=complex)
    if j0 > 0:
        rhs[3 + 6 * (j0 - 1) + 1, 0] = 1.0
        rhs[3 + 6 * (j0 - 1) + 3, 1] = 1.0
    try:
        Y = la.solve_banded((kl, ku), ab, rhs, check_finite=False)
    except la.LinAlgError:                  # exactly singular in floating point
        return None, trans, j0
    Y = Y.reshape(N + 1, 6, 2)
    state = Y[:, :5, :].copy()
    state[:, 4, :] = Y[:, 5, :] - Y[:, 4, :]  # C = z - delta
    return state, trans, j0


def _fu_estimate(Yb: np.ndarray, Yr: np.ndarray, pieces: list, trans_r: list,
                 zero: np.ndarray) -> float:
    """Refine-2 determinacy estimate: FU_EST_FACTOR x the largest difference of
    the base and the halved layouts' fluxes at the probes, per component (group
    i, source j) relative to that component's largest |halved-layout flux| there,
    worst component. Probes: the base nodes (the halved layout's even nodes) and
    the base segments' midpoints (its odd nodes; the base value propagated from
    the segment's left node by the halved transfer). Skipped: a structurally
    zero component (``zero[i, j]``, :func:`_fu_structural_zeros`; its computed
    values are roundoff of the other group's) and one that vanishes in both
    layouts; inf if a value is not finite or a component vanishes in the halved
    layout only."""
    half = np.concatenate([np.broadcast_to(t, (k, 5, 5))
                           for t, (_, _, k, _) in zip(trans_r, pieces)])
    mid = np.einsum('kml,klj->kmj', half, Yb[:-1])
    flux = [0, 2]
    base = np.concatenate([Yb[:, flux, :], mid[:, flux, :]])
    ref = np.concatenate([Yr[0::2][:, flux, :], Yr[1::2][:, flux, :]])
    if not (np.all(np.isfinite(base)) and np.all(np.isfinite(ref))):
        return math.inf
    worst = 0.0
    for i in range(2):
        for j in range(2):
            if zero[i, j]:
                continue
            num = float(np.abs(base[:, i, j] - ref[:, i, j]).max())
            den = float(np.abs(ref[:, i, j]).max())
            if den == 0.0:
                if num == 0.0:
                    continue
                return math.inf
            worst = max(worst, num / den)
    return FU_EST_FACTOR * worst


def _fu_structural_zeros(M: np.ndarray) -> np.ndarray:
    """(2, 2) mask of the cross-group components that vanish identically: G_21 when
    group 2 is fed neither by the group-1 flux nor by the precursors
    (M[3, 0] = M[3, 4] = 0: sigma_r = 0, chi_p2 nu_sigma_f1 = 0, chi_d2 = 0), G_12
    when group 1 is fed neither by the group-2 flux nor by the precursors
    (M[1, 2] = M[1, 4] = 0). The group then obeys a homogeneous equation with zero
    flux at both faces, so its response is 0 (a singular group block makes the
    whole system singular, refused)."""
    zero = np.zeros((2, 2), dtype=bool)
    zero[1, 0] = M[3, 0] == 0 and M[3, 4] == 0
    zero[0, 1] = M[1, 2] == 0 and M[1, 4] == 0
    return zero


def _fu_green_points(xs: np.ndarray, x0: float, omega: float, p: dict) -> np.ndarray:
    """G (len(xs), 2, 2) at the points xs for one (x0, omega): the base layout's
    node states, each point propagated from the node at or left of it in its
    piece (x < x0: the left piece; x >= x0: the right piece, the state after
    the jump); structurally zero components (:func:`_fu_structural_zeros`) are
    returned as exact zeros. ValueError when the matrix is not numerically
    determined (refine-2 estimate above FU_NULL_TOL), the layout is too long, or a
    value is not finite."""
    a, u = p['a'], p['u']
    M = _fu_matrix(p, omega)
    gap = _fu_loop_gap(p, omega)
    if not (np.all(np.isfinite(M)) and np.isfinite(gap)):
        raise ValueError(f'u = {u!r} cm/s is too small: the precursor terms (lam + i omega)/u '
                         'and beta nu_sigma_f/u of the state matrix, or the loop transfer, '
                         'are not finite in double precision (u = 0 is the static limit)')
    rate = _fu_rate(p, omega)
    pieces = _fu_layout(a, x0, rate, 1)
    pieces_r = _fu_layout(a, x0, rate, 2)
    n_r = sum(k for (_, _, k, _) in pieces_r)
    if n_r > FU_MS_MAX_SEGS:
        raise ValueError(f'msr_two_group_finite_u: the slab (a = {a!r} cm, growth rate '
                         f'{rate:.3g} /cm at omega = {omega!r}) needs {n_r} segments for its '
                         f'determinacy check; at most {FU_MS_MAX_SEGS} are supported')
    with np.errstate(all='ignore'):
        Yb, _, _ = _fu_nodes(M, gap, pieces, x0)
        Yr, trans_r, _ = _fu_nodes(M, gap, pieces_r, x0)
        zero = _fu_structural_zeros(M)
        est = (math.inf if Yb is None or Yr is None
               else _fu_estimate(Yb, Yr, pieces, trans_r, zero))
    if not est <= FU_NULL_TOL:
        stiff = abs(M[4, 4]) * max(hp for (_, _, _, hp) in pieces)
        why = (f'; the precursor mode spans {stiff:.3g} e-folds per segment: u = {u!r} '
               'cm/s is too small for double precision (u = 0 is the static limit)'
               if stiff > 1e+3 and not math.isfinite(est) else '')
        raise ValueError(f'msr_two_group_finite_u: the Green\'s matrix at x0 = {x0!r}, '
                         f'omega = {omega!r} is numerically undetermined (refine-2 estimate '
                         f'{est:.3e} of the worst group and source column, above '
                         f'{FU_NULL_TOL:g}; a = {a!r} cm, '
                         f'{sum(k for (_, _, k, _) in pieces)} segments){why}')
    out = np.empty((xs.size, 2, 2), dtype=complex)
    starts = []
    first = 0
    for (lo, _, k, hp) in pieces:
        starts.append((lo, k, hp, first))
        first += k
    left = starts[0] if pieces[0][0] < x0 else None
    right = starts[-1] if pieces[-1][1] > x0 else None
    for q, xq in enumerate(xs):
        piece = left if xq < x0 else right
        if piece is None:                   # x = x0 = a: the last node
            y = Yb[-1]
        else:
            lo, k, hp, first = piece
            nodes = lo + np.arange(k) * hp
            i = max(0, int(np.searchsorted(nodes, xq, side='right')) - 1)
            dx = float(xq) - float(nodes[i])
            y = Yb[first + i] if dx == 0.0 else la.expm(M * dx) @ Yb[first + i]
        out[q, 0, :] = y[0]
        out[q, 1, :] = y[2]
    out[:, zero] = 0.0                      # exact: roundoff of the other group
    if not np.all(np.isfinite(out)):
        raise ValueError(f'msr_two_group_finite_u: non-finite Green\'s matrix at x0 = {x0!r}, '
                         f'omega = {omega!r} (u = {u!r} cm/s)')
    return out


def msr_two_group_finite_u(x, x0, omega, *, a: float, D1: float, D2: float,
                           nu_sigma_f1: float, nu_sigma_f2: float,
                           sigma_a1: float, sigma_a2: float, sigma_r: float,
                           beta: float, lam: float, v1: float, v2: float,
                           chi_p1: float, chi_p2: float, chi_d1: float, chi_d2: float,
                           u, loop_length=None, r: float = 1.0, form: str) -> np.ndarray:
    """Finite-velocity (moving-fuel) two-group neutron-noise Green's matrix for a
    bare slab with zero flux at x = +-a (centered x in [-a, a]), one precursor
    family (delayed fraction beta, decay lambda, delayed spectrum chi_d), prompt
    spectrum chi_p, fuel speed u, loop length loop_length (cm) or None for an
    open inlet, return fraction r. D form: L G = I delta, so the msrnoise response
    to a unit source is -G. exp(+i omega t). ``form`` keyword-only with no default:
    'D' as computed, 'grad2' returns G[i, j] D_j.

    u = 0 delegates to :func:`iet_green_matrix` (static limit, open inlet).

    u > 0: the state y = (phi_1, J_1, phi_2, J_2, C) obeys y' = M(omega) y with
    J_j jumping by +1 at x0 (source group j), phi_g = 0 at x = +-a and
    C(-a) = r exp(-(lam + i omega) loop_length/u) C(a) (0: open inlet). It is
    solved by multiple shooting (TASK-20261018-01 F1): exact propagators
    expm(M h) on segments of at most min(FU_MS_SEG, FU_MS_GROWTH/rate) cm
    (rate = max(0, max Re eig M), :func:`_fu_rate`), cut at x0, and one banded
    system of the node states (:func:`_fu_nodes`, which carries the precursor
    as its deficit from C(a), so that a fast fuel's small loss per circuit is
    not lost to cancellation); each point is propagated from the node at or
    left of it. A second layout with every segment halved gives the estimate
    FU_EST_FACTOR x the largest flux difference at the nodes and segment
    midpoints, per group and source column relative to that component's
    largest |flux| (:func:`_fu_estimate`); above FU_NULL_TOL = 1e-3 (or not
    finite) the matrix is refused with ValueError ("numerically
    undetermined"), never returned. The estimate is made per (x0, omega), on
    probes independent of the requested x. Until F1 one propagator spanned the
    slab, and its roundoff grew like exp(rate 2a): matrices wrong by 1e-4 to
    1e+4 came back from a = 75-150 cm without an error.

    Measured reach (owl, three media of rates 0.13-0.34 /cm, TASK-20261018-01
    F1): every probed slab up to a = 2000 cm (L = 4000 cm, 400 segments)
    returns and agrees with flowing.green_function to that solver's own error
    (<= 1.3e-8; the closed form <= 1.6e-13 from a 160-digit truth at a = 500
    cm); speeds 1e-35 to 1e+300 cm/s, closed and open circuits. The estimates
    are measurements on the configurations named, not a bound; at the
    roundoff level they move with a, x0, omega and u:
    - F1 probes (the three media, a = 200-2000 cm, x0 = 0.2a, u = 0.01 to
      1e+8 cm/s, open inlet and a loop of 8a, omega = 0.1 and 10 rad/s):
      <= 7.4e-13;
    - slow-fuel test of tests/test_msr_finite_u.py (u <= 1e-6 cm/s, below):
      up to 1.04e-11 (shipped medium, a = 1000 cm);
    - review r3 scans (open inlet; x0 = 0.2a, -0.6a, 0.55a, 0.85a and -0.1a;
      omega = 0, 1, 5 and 30 rad/s; u = 1e-35 to 1e+3 cm/s): shipped medium
      up to 5.1e-11 (a = 1654 cm, u = 1e-9 cm/s; 4.2e-11 at u = 1e-3 cm/s,
      2.4e-11 at a = 1990 cm and u = 1e-35 cm/s), the stiff medium below
      6.2e-11 (a = 2.86 cm, u = 1e-6 cm/s), and a fifth medium (D = 1.3,
      0.5 cm; chi_p = 0.95, 0.05; chi_d = 0.85, 0.15; rate 0.21 /cm) 2.0e-10
      (a = 1092 cm, u = 1e-35 cm/s, x0 = 0.85a, omega = 0).
    Layout limit: at most FU_MS_MAX_SEGS segments in the halved layout,
    a <= ~5e4 cm at rate <= 0.6 /cm. Precision floor at slow fuel: the stiff
    precursor mode (eigenvalue ~ -(lam + i omega)/u) makes scipy's expm
    lose accuracy in each segment transfer (1e-13 at u = 1e-3, 3e-10 at 1e-6,
    1.2e-8 for u <= 1e-9 cm/s), by the same amount in both layouts, so the
    estimate does not see it.

    For u <= 1e-6 cm/s this error accumulates over the segments: it grows with
    the slab length, i.e. with the segment count, and on a stiff medium it is
    larger and does not follow the length; the estimate (up to 2.0e-10 on the
    scans above) sees neither. The figures below are measurements, not a
    bound, against the static form iet_green_matrix per component (max over x
    of |G[i, j] - G_static[i, j]| divided by max over x of |G_static[i, j]|,
    worst response group i and source group j; open inlet, u = 1e-9, 1e-20
    and 1e-35 cm/s, omega = 0, 1 and 30 rad/s; TASK-20261018-01 F1):
    - review r2 (21 points, x0 = 0.2a): test fixture 4.8e-8 at a = 40 cm (9
      segments), not monotone in a (6.3e-9 at 1000 cm, 2.6e-8 at 2000 cm);
      shipped medium 1.1e-8 at a = 40 cm, 1.1e-7 at 1000 cm (200 segments)
      and 2.0e-7 at 2000 cm (400 segments); a third medium (D = 1.7, 0.6 cm;
      chi_p = 0.7, 0.3; chi_d = 0.6, 0.4) 1.3e-8, 2.5e-7 and 4.4e-7;
    - dense scan (160 half-widths log-spaced over a = 8-2000 cm; 11 points,
      x0 = 0.2a, -0.6a and 0.55a) of four media with 10 cm segments (rates
      0.11-0.34 /cm: the test fixture, the shipped, a fast-spectrum and the
      third medium): up to 7.6e-8 at a <= 50 cm (test fixture, a = 11.3 cm),
      growing by up to 4.4e-9 per segment, above 2e-7 from a = 276 cm
      (shipped) and up to 7.0e-7 at a = 2000 cm (third medium);
    - stiff medium (the test fixture with D2 = 0.04 cm, sigma_a2 = 1.0 /cm and
      nu_sigma_f2 = 0.5 /cm: rate 4.87 /cm, 1.23 cm segments; the same scan
      over 120 half-widths, a = 2-2000 cm): 1.1e-8 to 1.29e-6 in G[2, 1],
      above 2e-7 from a = 2.1 cm (4-5 segments), largest at a = 20.4 cm (34
      segments), 5.4e-7 at 2000 cm (about 3250 segments); 5.4e-9 to 7.6e-8
      at u = 1e-6 cm/s.
    At u = 1e-6 cm/s the distance also holds the physical O(u) part, linear in
    u (1e-3 of the distance at u = 1e-3 cm/s, where this function agrees with
    flowing.green_function to 4.6e-12): <= 1.2e-8 on the test slabs a <= 50
    cm, but growing with the slab to 3.7e-8 (test fixture) and 5.3e-7 to
    6.3e-7 (the other three media) at a = 2000 cm, the size of the numerical
    error there. For a static fuel the accurate route is u = 0, which
    delegates to the closed form iet_green_matrix (measured against independent
    static solutions, not a bound: within 1.7e-13 on the slow-fuel test's
    configurations up to a = 2000 cm, 7.8e-13 on the shipped medium at
    a = 1654 cm, x0 = 0.55a, omega = 0, review r3). From u ~ 1e-35 to 1e-39
    cm/s down (by medium, omega and x0) the transfers overflow and the call
    is refused (the message names u).

    Input rules (ValueError): a, D_g, lam, v_g finite and > 0; cross sections
    finite and >= 0; beta in [0, 1); chi_p and chi_d each finite, >= 0 and
    summing to 1 within FU_SPECTRUM_TOL = 1e-12 (flowing's spectrum rule, also
    at u = 0); u finite and >= 0; r in [0, 1]; loop_length None or finite and
    >= 0; x, x0 in [-a, a]. Also refused: a state matrix, loop transfer or
    result that is not finite (an extremely slow fuel), a halved layout of more
    than FU_MS_MAX_SEGS segments, and an estimate above FU_NULL_TOL."""
    _check_form(form)
    _finite_positive(a=a, D1=D1, D2=D2, lam=lam, v1=v1, v2=v2)
    _finite_nonnegative(nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
                        sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r,
                        chi_p1=chi_p1, chi_p2=chi_p2, chi_d1=chi_d1, chi_d2=chi_d2)
    _check_beta(beta)
    _fu_check_spectrum('chi_p', chi_p1, chi_p2)
    _fu_check_spectrum('chi_d', chi_d1, chi_d2)
    if isinstance(u, bool) or np.iscomplexobj(u):
        raise ValueError(f'u must be a finite nonnegative scalar (got {u!r})')
    u = float(u)
    if not (np.isfinite(u) and u >= 0):
        raise ValueError(f'u must be a finite nonnegative scalar (got {u!r})')
    if isinstance(r, bool) or np.iscomplexobj(r):
        raise ValueError(f'r must be a finite scalar in [0, 1] (got {r!r})')
    r = float(r)
    if not (np.isfinite(r) and 0 <= r <= 1):
        raise ValueError(f'r must be a finite scalar in [0, 1] (got {r!r})')
    if loop_length is not None:
        if isinstance(loop_length, bool) or np.iscomplexobj(loop_length):
            raise ValueError('loop_length must be None or a finite length >= 0 (cm)')
        loop_length = float(loop_length)
        if not (np.isfinite(loop_length) and loop_length >= 0):
            raise ValueError(f'loop_length must be None or finite and >= 0 (got {loop_length!r})')
    if u == 0:
        return iet_green_matrix(x, x0, omega, a=a, D1=D1, D2=D2,
                                nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
                                sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r,
                                beta=beta, lam=lam, v1=v1, v2=v2,
                                chi_p1=chi_p1, chi_p2=chi_p2, chi_d1=chi_d1,
                                chi_d2=chi_d2, form=form)
    x = _positions(x, -a, a, 'x')
    x0 = _positions(x0, -a, a, 'x0')
    w = _omega(omega)
    x, x0, w = np.broadcast_arrays(x, x0, w)
    orig = x.shape
    xf = np.ravel(x)
    x0f = np.ravel(x0)
    wf = np.ravel(w)
    p = dict(a=a, D1=D1, D2=D2, nu_sigma_f1=nu_sigma_f1, nu_sigma_f2=nu_sigma_f2,
             sigma_a1=sigma_a1, sigma_a2=sigma_a2, sigma_r=sigma_r, beta=beta, lam=lam,
             v1=v1, v2=v2, chi_p1=chi_p1, chi_p2=chi_p2, chi_d1=chi_d1, chi_d2=chi_d2,
             u=u, loop_length=loop_length, r=r)
    out = np.empty((xf.size, 2, 2), dtype=complex)
    groups: dict = {}
    for i in range(xf.size):
        groups.setdefault((float(x0f[i]), float(wf[i])), []).append(i)
    for (x0v, wv), idx in groups.items():
        idx = np.asarray(idx)
        out[idx] = _fu_green_points(xf[idx], x0v, wv, p)
    out = out.reshape(orig + (2, 2))
    if form == 'grad2':
        out = out * np.array([D1, D2])
    return out


# aliases
msr_two_group_finite_u_green_matrix = msr_two_group_finite_u
msr_fast_two_group_green_matrix = msr_two_group_finite_u
