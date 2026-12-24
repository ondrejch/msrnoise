"""Void-fraction continuum noise on 1-D slabs (card TASK-20261025-07, P1).

A continuum void fraction alpha(x, t) driven by the pump-bowl pressure
(M-C1) and, as a labeled option, by a gas-mass fluctuation carried through
a dispersive loop (M-C2), grounded in the MSRE reports ORNL-TM-2315
(Fry, Kryter, Robinson 1968, helium void fraction from neutron noise) and
ORNL-TM-2318 (Robinson, Fry 1969, void fraction from pump-bowl pressure
perturbations). Every named input below carries its grounding status from
the card's Table A — grounded in the reports, a labeled assumption, or not
supported by the reports; the module records the status per input in
describe().

Model (core coordinate x in [0, L] along the upward flow, salt speed u):

* M-C1, compression (grounded; on by default): delta alpha_C(x, omega) =
  -alpha0 delta P(omega)/P0, uniform in x: a quasi-static pressure, the
  same at every point of the core (acoustic transit and the hydrostatic
  profile neglected, labeled). The reports' own postulated mechanism: the
  entrained helium is compressible, its density proportional to the
  absolute pressure (ORNL-TM-2318, pp. 6-8, 21; delta alpha/alpha0 =
  -delta P/P0). Cell factor 1 in every cell, the rank-1 factor of
  noise_field.propagating at u_p = math.inf, so the detector transfer is
  h_inf = field_csd(..., propagating(system, 1.0, u_p=math.inf))
  ['rank1_factor'].
* M-C2, transported option (labeled: the driver is NOT supported by the
  MSRE reports — ORNL-TM-2315, p. 15, eliminates a gas-injection
  fluctuation by its spectral shape; off by default). A relative gas-mass
  fluctuation theta(omega) with one-sided per-Hz PSD S_theta, independent
  of delta P, is created at the pump bowl, reaches the core inlet through
  the loop, and recirculates with return fraction r of the core-outlet
  fluctuation:

      L(omega) = phi(omega)/(1 - r phi(omega) exp(-i omega tau_c)),
      tau_c = L_core/u_g,

  phi the loop law: 'gamma' (tanks in series, labeled: no law or value in
  the reports; the reports' plug-flow calculation predicts sharp n/T_c
  humps that the data lack, mixing suspected) phi = (1 + i omega
  tau_L/n)^(-n) computed exactly as exp(-n*log(1 + i*omega*tau_L/n)), mean
  tau_L, n >= 1 integer stages; or 'plug', phi = exp(-i omega tau_L).
  'plug' with r = 1 is refused (poles on the real axis). r lies in [0, 1].
  delta alpha_T(x, omega) = alpha0 theta(omega) L(omega) exp(-i omega
  x/u_g), cell factor w(u_g), detector transfer h_g = the rank1_factor at
  u_p = u_g.
* Carrier speed (the reports' slip form, ORNL-TM-2318, p. 7): u_g = S u,
  S = (1 - alpha0)/(K - alpha0), K > alpha0; default K = 1.0 gives
  S = 1.0 exactly (no slip). tau_c = L_core/u_g is stored on the continuum
  whatever the component set is.
* Detector CSD, from rank-1 factors only (never K_T Sigma K_T^H:
  msrnoise builds low-rank CSDs from their factors). Channels: the
  pressure first (channel 0, unit pressure_unit: only delta P/P0 enters
  the physics), then the D detectors. Modes q = 0 (delta P) and, when the
  transported option is on, q = 1 (theta); the modes are independent, so
  their contributions add as powers:

      K_aug(omega) = [[1, 0], [-(alpha0/P0) h_inf, alpha0 L(omega) h_g]],
      S_aug = sum_q S_q,q k_q k_q^H + S_e,aug,  S_q = diag(S_P, S_theta),

  a (1 + D) x Q kernel per omega (Q = 1 without the transported option).
  With compression=False the delta P mode still drives the pressure
  channel (K_aug[0, 0] = 1) and its detector entries are 0. S_e,aug holds
  the detector noise (if any) with zero pressure row and column (no noise
  on the pressure record). The detector block of S_aug is S_y. Both
  detector components are proportional to alpha0^2 at fixed S_P/P0^2 and
  S_theta — a model property; the reports' NPSD proportional to V^2 does
  not by itself discriminate compression from a bubble stream.
* Records via synthesis.synthesize_modes (the two-stage route: mode
  records x_q first, delta P then theta, then the detector noise; the
  same draw order, scaling and checks). The pressure record is channel 0
  of x (and equals x_q[0] bitwise: its kernel row is 1 on the delta P
  mode and 0 elsewhere, and S_e,aug's pressure row is 0), as the reports'
  pressure-and-flux experiment had.

Standing localized sources (card TASK-20261025-07, P2a: V8, a blockage as
an absorber of variable strength; V10, a standing hot spot). A source q is
one real scalar process q(omega) with a fixed spatial factor s_q(x),
p_q(x, omega) = q(omega) s_q(x):

* L1 spectrum laws (one-sided per Hz, the source's amplitude unit
  squared): a nonnegative scalar (white); lorentzian_psd(level, tau),
  level/(1 + (omega tau)^2) (spectra.lowpass_csd at corner 1/(2 pi tau));
  band_psd(level, f_lo, f_hi), level where f_lo <= omega/(2 pi) <= f_hi
  (both edges included), 0 elsewhere; or any callable of omega.
* L2 shapes (real, one value per cell, never normalized): 'window'
  [x_lo, x_hi], the overlap fraction of each cell; 'gaussian' (x0, width),
  exp(-(x_c - x0)^2/(2 width^2)) sampled at the cell centers x_c (not a cell
  average); 'explicit', a finite real (n,) array, not all zero. On a slab
  they are noise_sim.window/gaussian/explicit(...).cell_values.
* L3 terms: the blockage takes the caller's element terms; the hot spot
  takes hot_spot_terms, per kelvin of salt temperature, in one of three
  forms ('production', 'derivative', 'expansion').
* L4 transfer: h_q(omega) = K_T(omega) s_q, K_T =
  noise_field.element_kernel (D, n). No exact route covers these sources:
  exact_route_checked is False at every omega.
* L5 CSD: the sources are independent, S_y = sum_q g_q g_q^H + S_e with
  g_q = sqrt(S_q) h_q, each term exactly Hermitian (powers add, never
  amplitudes).
* L6 records: channels 0..Q-1 are the source strengths, Q..Q+D-1 the
  detectors; S_aug = sum_q S_q k_q k_q^H + (0 (+) S_e), k_q = (e_q; h_q),
  synthesized in one synthesis.synthesize_csd call, factor 'cholesky' by
  default (positive definite S_aug required and checked first, naming the
  source or detector; factor='eigh' the opt-in).

The salt-carried hot spot (card TASK-20261025-07, P2b: V10 plume, with heat
exchange). A salt temperature fluctuation T_s(omega) (K) imposed at x_s is
carried downstream at u and exchanges heat with the graphite, the continuum
limit of msrnoise.feedback's salt and graphite rows (single pass):

* T(x, omega) = T_s exp(-kappa (x - x_s)) for x >= x_s, 0 upstream; kappa =
  (i omega/u)(1 + a_f/(i omega + a_g)), a_f = hA/M_f, a_g = hA/M_g (1/s,
  >= 0; a_f > 0 needs a_g > 0); graphite Gamma = T a_g/(i omega + a_g).
* Plume factor w_k: the exact cell average of exp(-kappa (x - x_s)) over
  the part of cell k at or beyond x_s, w_k = (l_k/dx_k) exp(-kappa (alpha_k
  - x_s)) E1(kappa l_k), E1(z) = (1 - exp(-z))/z (series for small |z|);
  0 upstream.
* Transfer h = K_T,salt w + [a_g/(i omega + a_g)] K_T,graphite w; CSD and
  records through localized_csd and localized_records unchanged.

A blockage as a flow change in one channel (card TASK-20261025-07, P2c:
V9). On an msrnoise.fv2d x-z system, one real scalar salt-speed
fluctuation delta_u(t) (cm/s) acts uniformly along z on every column of a
set B (the channel; k = 0, no carried speed pattern):

* V9-M1 source: per unit delta_u the column speeds move by c_j;
  redistribution 'none': c_j = 1 on B, 0 elsewhere (the total flow
  changes); 'conserved': c_j = 1 on B and -A_B/A_R on the rest R (A_j =
  grid.column_areas(), A_B and A_R the sums over B and R, so sum_j c_j A_j
  = 0); 'conserved' with R empty is refused.
* V9-M2 forcing: b = -sum_j c_j (dA/du_j)|_(omega = 0) x0 = -(D_B x0) +
  (A_B/A_R)(D_R x0) (the second term for 'conserved' only), D_S =
  fv2d.block_velocity_derivative(sys2, 0.0, S), x0 = sys2.pack(phi0, c0):
  precursor rows only, the linearized upwind product delta_u C about the
  static state with the loop time held and the loop transit unmodulated.
  A mixed inlet adds (corrected 2026-12-21, TASK-20261221-02)
  (u_i/dz_0) [h_c(omega) - h_c(0)] sum_j dw_j C0_(c,j,out) to the inlet
  rows, dw_j = (c_j A_j - w_j sum_l c_l A_l)/Q, w_j = u_j A_j/Q, Q = sum_k
  u_k A_k, h_c = transport.loop_transfer: the salt that enters now carries
  h_c(0) (the static inlet concentration), and the change of the outlet
  mixing weights reaches the inlet one loop time later, so it carries
  h_c(omega) in total, and b = b(omega). Under 'none' the total flow
  changes, and the change of the loop transit that a loop of fixed volume
  would then have is omitted; under 'conserved' the total flow, and so that
  transit, is unchanged. A channel inlet (one loop per column) holds its
  loop times under both.
* V9-M3 transfer: h_d(omega) = E_d(omega) N_d y_d(omega)^T b, y_d =
  A(omega)^{-T} r_d (fv2d.importance; method 'adjoint', default) or r_d^T
  x, x = fv2d.solve(sys2, omega, source_c=<b's precursor part>)['x']
  (method 'forward'); N_d = 1/y0_d for 'own' detectors, else 1. Per unit
  delta_u (cm/s); x-z only.
* V9-M4 flags: advected_above_omega_res above fv2d.advected_omega_res
  (reported, not refused); exact_route_checked False at every omega; the
  band flags.
* V9-M5: a FlowSource is accepted by localized_csd and localized_records
  wherever a LocalizedSource is; its record channel is 'q:<name>' with unit
  'cm/s'.

The flow source on the cylinder (card TASK-20261025-07, P2d: V9 on an
msrnoise.fv2d r-z system, by azimuthal orders m = 0..m_max):

* V9c-M1 source: one real scalar delta_u(t) (cm/s), uniform along z. A ring
  (a FlowSource on radial columns; azimuthally uniform, order 0 only): the
  columns move by c_j exactly as V9-M1, A_j = grid.column_areas() (the
  annuli). An azimuthally localized channel (DiskFlowSource, a
  modal.disk_channel section S): the speed field delta_u 1_S(r, theta),
  whose order projections on the radial columns are w_c,m,i, w_s,m,i =
  fv2d.rz_source_weights(sys2, shape, m_max)['cos'], ['sin']; 'conserved'
  adds the common shift -A_S/A_R on the rest of the cross-section (A_S =
  sum_i w_c,0,i A_i, A_R = sum_i A_i - A_S): the weights w_c,0 - (A_S/A_R)(1
  - w_c,0) at order 0 and (1 + A_S/A_R) w_m at m >= 1; refused when A_R <= 0.
  The static state is the system's own (axisymmetric).
* V9c-M2 forcing per order m: b_c,m = -sum_i w_c,m,i D_i^(m) x0 (b_s,m
  likewise), D_i^(m) = fv2d.block_velocity_derivative(sys2, 0.0, [i],
  order=m) (a mixed inlet's weight term at order 0 only, there with
  h_c(omega) by the addition of V9-M2 with c = w_c,0, its static inflow
  with h_c(0) at every order: + w_m,i C0_in/dz_0 on the inlet rows at m >=
  1, amended 2026-11-20; a channel inlet's loop term at every order); a
  ring at order 0 in P2c's set form -(D_B x0) + (A_B/A_R)(D_R x0). Precursor
  rows only; orders whose weights are all zero are not solved.
* V9c-M3 transfer: h_d = E_d N_d sum_m [c_d,m y_d,m^T b_c,m + s_d,m y_d,m^T
  b_s,m], y_d,m = A_m(omega)^{-T} r_d,m (splu of sys2.block(omega,
  order=m), transposed solve; 'adjoint', default) or r_d,m^T x per cos and
  sin with x = fv2d.solve(..., order=m) ('forward'); r_d,m, c_d,m, s_d,m
  and y0 (order 0) from fv2d.rz_detector_rows; N_d = 1/y0_d for 'own';
  partial sums at the requested checkpoints.
* V9c-M4, M5: the flags of V9-M4 (no exact route); a DiskFlowSource is
  accepted by localized_csd and localized_records (channel 'q:<name>', unit
  'cm/s').

The labeled synthetic bubble stream (card TASK-20261025-07, P1s; every
public name carries 'synthetic'; synthetic: no bubble size, rate, slip
value or stripping efficiency is given in the MSRE reports). A Poisson
stream of bubble size classes c on a 1-D slab, x in [0, L] along the flow:

* M1 population: injection rate nu, class fractions p_c (|sum - 1| <=
  1e-12, never renormalized), nu_c = nu p_c, V_c = pi d_c^3/6, v_c =
  V_c/A.
* M2 slip (SYNTHETIC_SLIP_LAWS): 'none', 'table', 'stokes', 'hadamard'; u_c
  = u +- u_slip (orientation of the buoyant laws), Re <= RE_MAX.
* M3 one pass: amplitude a_c F_c(k_c) exp(-i k_c x) exp(-i omega t_n), a_c
  = v_c/u_c, k_c = omega/u_c, F_c = 1 ('point') or the sphere's
  synthetic_form_factor at z = k_c d_c/2.
* M4 recirculation: K_n >= 1 passes, P(K >= j + 1) = q^j, q the per-pass
  survival probability in [0, 1); cluster gain G_c ('plug': (1 + q)/|1 - q
  exp(-i omega T_c)|^2, T_c = L/u_c + loop_time_s; 'gamma': (1 - q^2
  |phi_c|^2)/((1 - q) |1 - q phi_c|^2), phi_c = exp(-i omega L/u_c)
  phi_loop); alpha_c = nu_c v_c/((1 - q) u_c).
* M5 CSD: s_c = 2 nu_c a_c^2 F_c^2 G_c, S_y = sum_c g_c g_c^H + S_e, g_c =
  sqrt(s_c) h_c (classes independent; from factors only).
* M6 records: X_d,j = fs sum_c a_c F_c h_c,d sum_n sum_p exp(-i omega_j
  tau_n,p) on the band, every pass superposed; x = irfft(X, n=N); the
  draws per class: count, times, then (q > 0) the pass counts, then
  ('gamma') the loop transits.

Conventions (spectra.conventions() everywhere): one-sided per-Hz
densities, S_ij = E[Y_i conj(Y_j)], harmonic exp(+i omega t), K[omega,
detector, mode]. The module imports numpy, msrnoise.spectra and
msrnoise.synthesis at module level only; the slab routes import
msrnoise.noise_sim, msrnoise.noise_field (and hot_spot_terms
msrnoise.feedback for a channels= argument) inside their functions, and
the channel-flow routes msrnoise.fv2d and msrnoise.modal inside theirs
(the r-z flow routes and DiskFlowSource likewise),
and slab_synthetic_class_transfers msrnoise.noise_field inside its own, so
`import msrnoise.void_noise` loads no solver."""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from . import spectra
from . import synthesis

__all__ = ('ALPHA0_MAX', 'DiskFlowSource', 'FLOW_REDISTRIBUTIONS', 'FlowSource',
           'GRAVITY_CM_S2', 'GROUNDING_STATUSES', 'HOT_SPOT_FORMS',
           'LOCALIZED_KINDS', 'LOCALIZED_SHAPES', 'LOOP_LAWS',
           'LocalizedSource', 'PLUME_SERIES_RADIUS', 'PLUME_THERMAL_NOTE',
           'PlumeSource', 'RE_MAX', 'SYNTHETIC_FORMS', 'SYNTHETIC_NOTE',
           'SYNTHETIC_ORIENTATIONS', 'SYNTHETIC_SLIP_LAWS',
           'SyntheticBubbleClass', 'SyntheticBubblePopulation',
           'VoidContinuum', 'band_psd',
           'channel_flow_forcing', 'channel_flow_transfers',
           'channel_flow_weights', 'conventions',
           'continuum_csd', 'continuum_records', 'disk_flow_source',
           'flow_source',
           'hot_spot_terms',
           'localized_csd', 'localized_records', 'localized_source',
           'loop_factor', 'lorentzian_psd', 'plume_decay', 'plume_factor',
           'plume_source', 'rz_flow_forcing', 'rz_flow_transfers',
           'rz_flow_weights', 'slab_continuum_transfers',
           'slab_localized_transfers', 'slab_plume_transfers',
           'slab_synthetic_class_transfers', 'synthetic_bubble_csd',
           'synthetic_bubble_train', 'synthetic_class_weights',
           'synthetic_form_factor', 'synthetic_population',
           'synthetic_recirculation_gain', 'void_continuum')

ALPHA0_MAX = 0.01
"""Largest modeled mean void fraction (strict bound, < 1 %): a slug-flow
void fraction. The reports' 5-MW value is 0.023-0.045 vol % (ORNL-TM-2318,
pp. 39-42); the other scales they quote are not reconciled with it — at
most about 0.3 vol % of fuel volume displaced (ORNL-TM-2315, p. 24), and
the '2 to 3 %' of an earlier pressure-release test (ORNL-TM-2318, p. 21).
The bound exceeds the steady 5-MW and displaced-volume scales and stays
below every quoted release-test value."""

LOOP_LAWS = ('gamma', 'plug')
"""The loop-dispersion laws phi(omega) of M-C2: 'gamma', tanks in series,
phi = (1 + i omega tau_L/n)^(-n) with n >= 1 integer stages (relative
spread 1/sqrt(n)); or 'plug', phi = exp(-i omega tau_L)."""

GROUNDING_STATUSES = ('grounded', 'labeled assumption',
                      'not supported by the MSRE reports')
"""The statuses describe() reports per input, from the card's grounding
table (MSRE ORNL-TM-2315/-2318)."""

LOCALIZED_SHAPES = ('window', 'gaussian', 'explicit')
"""Spatial factors of a standing localized source (P2a, L2): 'window'
[x_lo, x_hi] (overlap fraction of each cell), 'gaussian' (x0, width)
(exp(-(x_c - x0)^2/(2 width^2)) at the cell centers) and 'explicit' (a
finite real per-cell array, not all zero); never normalized."""

HOT_SPOT_FORMS = ('production', 'derivative', 'expansion')
"""The hot-spot term forms of hot_spot_terms (P2a, L3; owner OQ-B2: all
three), per kelvin of salt temperature."""

LOCALIZED_KINDS = ('absorber', 'hot_spot')
"""Kinds of standing localized source: 'absorber' (V8, a blockage as an
absorber of variable strength) and 'hot_spot' (V10, a standing hot
spot)."""

_LOCALIZED_EXACT_ROUTE_NOTE = (
    'standing localized sources: partial windows and explicit covariances are '
    'not exact-route checked (`EXACT_ROUTE_NOT_CHECKED`)')

_LOCALIZED_LITERATURE = dict(
    handbook=('docs/kb/sources/pazsit-demaziere-2010-handbook.md: local '
              'component reach 10-20 cm around the disturbance (p. 1666); '
              'Figs. 12-13, absorber of variable strength and vibrating '
              'absorber (p. 1693), phase 174-180 deg for the absorber of '
              'variable strength; localization usable above 0.1 Hz (p. 1694); '
              'temperature coherence below 1 Hz (p. 1727)'),
    ssl=('docs/kb/sources/chvala-2024-msrr-ssl.md: 8 radial positions to '
         'identify a channel blockage (p. 5, sec. 3.4); local salt boiling '
         'behind a blocked channel'),
    suzuki=('docs/kb/sources/suzuki-shimazu-2008-jnst45.md: MSR temperature '
            'coefficients (Table 3, p. 577)'),
    note=('no kb card gives a blockage strength, a blockage spectrum, a '
          'hot-spot temperature spectrum or a hot-spot size: every such '
          'number is a labeled assumption'))

_PRESSURE_NOISE_NOTE = ('pressure noise the reports need: about 0.01-0.05 psi '
                        '(ORNL-TM-2315, p. 15)')
_LOOP_TIME_NOTE = ('the MSRE fuel-salt loop time is about 25 s (ORNL-TM-2315, '
                   'p. 12; ORNL-TM-2318, p. 39)')
_VOID_SCALE_NOTE = ('MSRE mean void 0.023-0.045 vol % at 5 MW, the spread of '
                    'the reports\' boundary-condition models, one condition '
                    '(ORNL-TM-2318, pp. 39-42)')


def _real_number(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)) or np.iscomplexobj(value) \
            or np.ndim(value) != 0:
        raise ValueError(f'{name} must be a finite real number')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite real number') from None
    if not np.isfinite(v):
        raise ValueError(f'{name} must be a finite real number')
    return v


def _positive_real(value, name: str) -> float:
    v = _real_number(value, name)
    if not v > 0:
        raise ValueError(f'{name} must be > 0, got {v!r}')
    return v


def _nonnegative_real(value, name: str) -> float:
    v = _real_number(value, name)
    if v < 0:
        raise ValueError(f'{name} must be >= 0, got {v!r}')
    return v


def _check_psd_arg(psd, name: str, *, none_ok: bool):
    """A one-sided per-Hz PSD: a nonnegative scalar or a callable of omega
    (the callable is evaluated and checked at each omega grid by
    _psd_column; a wrong-shaped return is refused there)."""
    if psd is None:
        if none_ok:
            return None
        raise ValueError(f'{name} is required: a nonnegative one-sided per-Hz '
                         'density (a scalar or a callable of omega)')
    if callable(psd):
        return psd
    return _nonnegative_real(psd, name)


def _psd_column(psd, omega: np.ndarray, name: str) -> np.ndarray:
    """The PSD evaluated on the omega axis as a (F,) nonnegative column."""
    if callable(psd):
        a = np.asarray(psd(omega))
        if np.iscomplexobj(a):
            raise ValueError(f'{name} must be a real one-sided per-Hz density; '
                             f'the callable returned complex values')
        try:
            a = a.astype(float)
        except (TypeError, ValueError):
            raise ValueError(f'{name} must return a real scalar or a real array '
                             'at the omega grid') from None
        if a.shape == ():
            col = np.full(omega.size, float(a))
        elif a.shape == omega.shape:
            col = a
        else:
            raise ValueError(f'{name} must return () (flat) or {omega.shape} at '
                             f'the omega grid, got {a.shape}')
    else:
        col = np.full(omega.size, _nonnegative_real(psd, name))
    if not np.all(np.isfinite(col)) or np.any(col < 0):
        raise ValueError(f'{name} must be finite and >= 0 at every omega (a '
                         f'one-sided per-Hz density; smallest or least value '
                         f'{col.min():g})')
    return col


def _loop_policy(loop_time_s, return_fraction, loop_law, loop_stages):
    """Validation shared by the continuum and loop_factor: (tau_L, r, law,
    n) with tau_L > 0, r in [0, 1], law in LOOP_LAWS, and for 'gamma' an
    integer n >= 1 ('plug' takes no stages); 'plug' with r = 1 is refused
    (the denominator 1 - exp(-i omega tau_c) vanishes at omega tau_c =
    2 pi m)."""
    tau_L = _positive_real(loop_time_s, 'loop_time_s')
    r = _real_number(return_fraction, 'return_fraction')
    if not 0.0 <= r <= 1.0:
        raise ValueError(f'return_fraction must lie in [0, 1], got {r!r}')
    if loop_law not in LOOP_LAWS:
        raise ValueError(f'loop_law must be one of {LOOP_LAWS}, got '
                         f'{loop_law!r}')
    if loop_law == 'gamma':
        n = loop_stages
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
            raise ValueError(f"loop_stages must be an integer >= 1 for the "
                             f"'gamma' law, not {type(n).__name__}")
        if n < 1:
            raise ValueError(f"loop_stages must be >= 1 for the 'gamma' law, "
                             f'got {n}')
        n = int(n)
    else:
        n = None
        if loop_stages is not None:
            raise ValueError(f"loop_stages takes no value for the 'plug' law "
                             f'(tau_L is its only parameter), got '
                             f'{loop_stages!r}')
        if r == 1.0:
            raise ValueError("return_fraction = 1 is refused with loop_law "
                             "'plug' (poles on the real axis: 1 - exp(-i "
                             'omega tau_c) vanishes at omega tau_c = 2 pi '
                             'm); use the gamma law or r < 1')
    return tau_L, r, loop_law, n


def _phi(omega: np.ndarray, tau_L: float, loop_law: str, n) -> np.ndarray:
    """phi(omega) of the loop law: 'plug' exp(-i omega tau_L); 'gamma'
    exp(-n*log(1 + i*omega*tau_L/n)), the (-n)-th power of 1 + i omega
    tau_L/n (the log form keeps the n = 10**6 limit accurate)."""
    if loop_law == 'plug':
        return np.exp(-1j*omega*tau_L)
    return np.exp(-n*np.log(1.0 + (1j*omega*tau_L)/n))


def loop_factor(omega_rad_s, *, tau_core_s, loop_time_s, return_fraction,
                loop_law, loop_stages) -> np.ndarray:
    """The loop recirculation factor L(omega) = phi(omega)/(1 - r phi(omega)
    exp(-i omega tau_c)) of M-C2 at every omega of the axis (rad/s, each
    > 0), as a complex (F,) array.

    tau_core_s the core transit tau_c = L_core/u_g (> 0); loop_time_s the
    mean loop transit tau_L (> 0: the loop law's own time scale, refused
    <= 0); return_fraction r in [0, 1]; loop_law 'gamma' (with loop_stages
    an integer >= 1) or 'plug' (with loop_stages None; r = 1 refused:
    poles on the real axis). Every refusal raises ValueError naming the
    input."""
    omega = spectra.frequency_axes(omega_rad_s)[1]
    tau_c = _positive_real(tau_core_s, 'tau_core_s')
    tau_L, r, law, n = _loop_policy(loop_time_s, return_fraction, loop_law,
                                    loop_stages)
    phi = _phi(omega, tau_L, law, n)
    return phi/(1.0 - r*phi*np.exp(-1j*omega*tau_c))


@dataclasses.dataclass(frozen=True)
class VoidContinuum:
    """A void-fraction continuum case (frozen; build it with
    void_continuum(), which validates every input; direct construction
    runs the same validation). Fields: the constructor inputs
    (mean_void_fraction, pressure_abs, pressure_psd, salt_speed_cm_s,
    core_length_cm, pressure_unit, compression, transport_psd,
    return_fraction, loop_time_s, loop_law, loop_stages, slip_K) and the
    derived transport (the transported option on), slip_ratio S,
    carrier_speed_cm_s u_g and tau_core_s = L_core/u_g (computed whatever
    the component set is). describe() lists every input with its
    grounding status (GROUNDING_STATUSES) and note."""
    mean_void_fraction: float
    pressure_abs: float
    pressure_psd: object
    salt_speed_cm_s: float
    core_length_cm: float
    pressure_unit: str = 'psi'
    compression: bool = True
    transport_psd: object = None
    return_fraction: object = None
    loop_time_s: object = None
    loop_law: str = 'gamma'
    loop_stages: object = None
    slip_K: float = 1.0
    transport: bool = dataclasses.field(init=False)
    slip_ratio: float = dataclasses.field(init=False)
    carrier_speed_cm_s: float = dataclasses.field(init=False)
    tau_core_s: float = dataclasses.field(init=False)

    def __post_init__(self):
        a0 = _real_number(self.mean_void_fraction, 'mean_void_fraction')
        if not 0.0 < a0 < ALPHA0_MAX:
            raise ValueError(f'mean_void_fraction must lie strictly in (0, '
                             f'{ALPHA0_MAX}), got {a0!r}')
        p0 = _positive_real(self.pressure_abs, 'pressure_abs')
        s_p = _check_psd_arg(self.pressure_psd, 'pressure_psd', none_ok=False)
        u = _positive_real(self.salt_speed_cm_s, 'salt_speed_cm_s')
        length = _positive_real(self.core_length_cm, 'core_length_cm')
        unit = self.pressure_unit
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'pressure_unit must be a nonempty string, got '
                             f'{unit!r}')
        compression = self.compression
        if not isinstance(compression, (bool, np.bool_)):
            raise ValueError('compression must be a bool')
        compression = bool(compression)
        s_th = _check_psd_arg(self.transport_psd, 'transport_psd', none_ok=True)
        transport = s_th is not None
        if transport:
            tau_L, r, law, n = _loop_policy(self.loop_time_s,
                                            self.return_fraction,
                                            self.loop_law, self.loop_stages)
        else:
            for name, value in (('return_fraction', self.return_fraction),
                                ('loop_time_s', self.loop_time_s),
                                ('loop_stages', self.loop_stages)):
                if value is not None:
                    raise ValueError(f'{name} is a transport-only input and '
                                     f'takes no value while transport_psd is '
                                     f'None, got {value!r}')
            if self.loop_law != 'gamma':
                raise ValueError('loop_law is a transport-only input; with '
                                 'transport_psd None it must stay at its '
                                 f"default 'gamma', got {self.loop_law!r}")
            tau_L = r = law = n = None
        if not (compression or transport):
            raise ValueError('at least one noise component must be on: keep '
                             'compression=True (the grounded case) or give '
                             'transport_psd')
        k = _real_number(self.slip_K, 'slip_K')
        if not k > a0:
            raise ValueError(f'slip_K must be > mean_void_fraction ({a0!r}), '
                             f'got {k!r}')
        s = (1.0 - a0)/(k - a0)
        u_g = u*s
        tau_c = length/u_g
        fields = dict(mean_void_fraction=a0, pressure_abs=p0,
                      pressure_psd=s_p, salt_speed_cm_s=u,
                      core_length_cm=length, pressure_unit=unit,
                      compression=compression, transport_psd=s_th,
                      slip_K=k)
        if transport:
            fields.update(return_fraction=r, loop_time_s=tau_L,
                          loop_law=law, loop_stages=n)
        for name, value in fields.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'transport', transport)
        object.__setattr__(self, 'slip_ratio', s)
        object.__setattr__(self, 'carrier_speed_cm_s', u_g)
        object.__setattr__(self, 'tau_core_s', tau_c)

    def describe(self) -> dict:
        """Every constructor input as dict(value, status in
        GROUNDING_STATUSES, note), the grounding table of the card; the
        derived quantities under 'derived' (no status; plain arithmetic of
        the inputs)."""
        d = dict(
            mean_void_fraction=dict(
                value=self.mean_void_fraction, status='grounded',
                note='the mean void fraction, uniform, of the salt column; ' +
                     _VOID_SCALE_NOTE),
            pressure_abs=dict(
                value=self.pressure_abs, status='grounded',
                note='the absolute cover-gas pressure: the MSRE normal cover '
                     'gas is 5 psig (ORNL-TM-2315, pp. 19-21), which plus the '
                     'standard atmosphere 14.696 psi gives 19.696 psia (our '
                     'arithmetic); only delta P/P0 enters the physics'),
            pressure_psd=dict(
                value=self.pressure_psd, status='labeled assumption',
                note='the pump-bowl pressure-noise PSD S_P (flat scalar or a '
                     'callable of omega), in ' + self.pressure_unit +
                     '^2/Hz; ' + _PRESSURE_NOISE_NOTE +
                     '; the level and the flat shape are the caller\'s'),
            pressure_unit=dict(
                value=self.pressure_unit, status='labeled assumption',
                note='the caller\'s pressure unit, carried through the '
                     'pressure record; only delta P/P0 enters the physics'),
            salt_speed_cm_s=dict(
                value=self.salt_speed_cm_s, status='labeled assumption',
                note='the salt speed of the toy slab; ' + _LOOP_TIME_NOTE +
                     ', and its split between the core and the loop is a '
                     'labeled choice (the reports give times, not speeds)'),
            core_length_cm=dict(
                value=self.core_length_cm, status='labeled assumption',
                note='the slab length L (meters of core it stands in is the '
                     'caller\'s labeled choice); with the salt speed it fixes '
                     'the core transit tau_c = L/u_g'),
            compression=dict(
                value=self.compression, status='grounded',
                note='M-C1: delta alpha_C(x, omega) = -alpha0 delta P(omega)/'
                     'P0, uniform in x — the compressibility mechanism the '
                     'reports themselves postulate and use to infer the void '
                     'from a pressure test (ORNL-TM-2318, pp. 6-8, 21); the '
                     'quasi-static pressure, acoustic transit and the '
                     'hydrostatic profile are neglected (labeled)'),
            transport_psd=dict(
                value=self.transport_psd,
                status='not supported by the MSRE reports',
                note='M-C2: the PSD S_theta of the relative gas-mass '
                     'fluctuation theta created at the pump bowl, a labeled '
                     'synthetic driver — the reports consider a gas-injection '
                     'fluctuation and eliminate it by its spectral shape '
                     '(ORNL-TM-2315, p. 15), so no MSRE value exists'),
            return_fraction=dict(
                value=self.return_fraction, status='labeled assumption',
                note='the fraction r of the core-outlet gas-mass fluctuation '
                     'returned through the loop; the reports\' Model A reads '
                     'full return (the void-continuity boundary condition, '
                     'ORNL-TM-2318, p. 21) — a labeled reading'),
            loop_time_s=dict(
                value=self.loop_time_s, status='labeled assumption',
                note='the mean loop transit tau_L of the gas; ' +
                     _LOOP_TIME_NOTE +
                     ' grounds the total, its loop-only value is labeled'),
            loop_law=dict(
                value=self.loop_law, status='labeled assumption',
                note='the recirculation law phi(omega): the reports\' '
                     'plug-flow calculation predicts sharp n/T_c humps that '
                     'the data lack, mixing suspected (ORNL-TM-2318, pp. 17, '
                     '39), so the loop is dispersive; no law or value in the '
                     'reports (gamma, tanks in series, or plug, pure delay)'),
            loop_stages=dict(
                value=self.loop_stages, status='labeled assumption',
                note='the number n of tanks in series for the gamma law '
                     '(relative spread of the loop transit 1/sqrt(n))'),
            slip_K=dict(
                value=self.slip_K, status='labeled assumption',
                note='the slip model of the reports, u_g = S u with S = '
                     '(1 - alpha0)/(K - alpha0) (ORNL-TM-2318, p. 7), K '
                     'unvalued there; K = 1 gives S = 1 (no slip, as the '
                     'single-velocity bubble models of [nt183] and '
                     '[ssm13] assume)'),
        )
        d['derived'] = dict(
            transport=self.transport,
            slip_ratio=dict(
                value=self.slip_ratio,
                definition='S = (1 - mean_void_fraction)/(slip_K - '
                           'mean_void_fraction)'),
            carrier_speed_cm_s=dict(
                value=self.carrier_speed_cm_s,
                definition='u_g = salt_speed_cm_s*S'),
            tau_core_s=dict(
                value=self.tau_core_s,
                definition='tau_c = core_length_cm/u_g'),
            compression_note=('the compression response is built from the '
                              'rank-1 factor of noise_field.propagating at '
                              'u_p = math.inf (cell factor 1); the '
                              'transported response from the factor at '
                              'u_p = u_g'),
        )
        return d


def void_continuum(*, mean_void_fraction, pressure_abs, pressure_psd,
                   salt_speed_cm_s, core_length_cm, pressure_unit='psi',
                   compression=True, transport_psd=None, return_fraction=None,
                   loop_time_s=None, loop_law='gamma', loop_stages=None,
                   slip_K=1.0) -> VoidContinuum:
    """Build a VoidContinuum (keyword-only; every argument validated).

    Required: mean_void_fraction alpha0 (strictly in (0, ALPHA0_MAX)); a
    finite positive absolute cover-gas pressure pressure_abs in
    pressure_unit; pressure_psd S_P, a nonnegative scalar or a callable of
    omega, in pressure_unit^2/Hz (one-sided per Hz); salt_speed_cm_s u >
    0; core_length_cm L > 0. Optional: pressure_unit (default 'psi',
    any nonempty string, recorded); compression (default True, bool);
    the transported option's transport_psd S_theta (None off by default;
    when given, return_fraction r in [0, 1], loop_time_s tau_L > 0 and the
    loop law (loop_law 'gamma' with loop_stages an integer >= 1, or 'plug'
    with loop_stages None) are required, and 'plug' with r = 1 is
    refused); slip_K K > alpha0 (default 1.0, giving the no-slip carrier
    u_g = u). At least one component must be on (compression or
    transport_psd). Transport-only inputs (return_fraction, loop_time_s,
    loop_law, loop_stages) must stay at their defaults when transport_psd
    is None. A callable PSD is evaluated at each omega grid (flat () or
    the grid's shape, real, finite, >= 0) and refused otherwise.
    Every refusal raises ValueError naming the input."""
    return VoidContinuum(mean_void_fraction=mean_void_fraction,
                         pressure_abs=pressure_abs, pressure_psd=pressure_psd,
                         salt_speed_cm_s=salt_speed_cm_s,
                         core_length_cm=core_length_cm,
                         pressure_unit=pressure_unit, compression=compression,
                         transport_psd=transport_psd,
                         return_fraction=return_fraction,
                         loop_time_s=loop_time_s, loop_law=loop_law,
                         loop_stages=loop_stages, slip_K=slip_K)


def slab_continuum_transfers(system, detectors, terms, cont, omega_rad_s):
    """The per-component detector transfer of a void continuum on a 1-D
    slab, from the rank-1 factors of its two components at the omega axis
    (rad/s, each > 0):

    * compression (when on): noise_field.propagating(system, 1.0,
      u_p=math.inf) -> h_inf = rank1_factor (F, D);
    * the transported option (when on): propagating(system, 1.0,
      u_p=cont.carrier_speed_cm_s) -> h_g (F, D).

    Returns dict(omega_rad_s, f_hz, h_inf, h_g (None for an off
    component), records={'compression': the full field_csd result or
    None, 'transport': likewise} (each carries propagating_unverified,
    propagating_verification, exact_route_checked,
    exact_route_verification and the rest of field_csd's keys),
    unverified (F,) = the OR of the components' propagating_unverified,
    exact_route_all (F,) = their AND, compression and transport (bools)).

    Takes a flowing noise system whose salt speed and mesh length match
    the continuum's within 1e-12 relative (ValueError otherwise, naming
    the mismatch); msrnoise.noise_field is imported inside this function
    only."""
    import msrnoise.noise_sim as _noise_sim
    _noise_sim.refuse_cell_system(system, 'void_noise.slab_continuum_transfers')
    kind = getattr(system, 'kind', None)
    if kind != 'flowing':
        raise ValueError(f'slab_continuum_transfers takes a flowing noise '
                         f'system (noise_sim.flowing_system), got kind '
                         f'{kind!r}')
    omega = spectra.frequency_axes(omega_rad_s)[1]
    u_system = float(system.u)
    if abs(system.u - cont.salt_speed_cm_s) > 1e-12*abs(system.u):
        raise ValueError(f'the system\'s salt speed {u_system!r} cm/s must '
                         f'match the continuum\'s salt_speed_cm_s '
                         f'{cont.salt_speed_cm_s!r} within 1e-12 relative')
    length = float(system.mesh.length)
    if abs(length - cont.core_length_cm) > 1e-12*length:
        raise ValueError(f'the system\'s mesh length {length!r} cm must match '
                         f'the continuum\'s core_length_cm '
                         f'{cont.core_length_cm!r} within 1e-12 relative')
    import msrnoise.noise_field as noise_field
    h_inf = h_g = None
    comp_res = trans_res = None
    if cont.compression:
        comp_res = noise_field.field_csd(
            system, detectors, terms,
            noise_field.propagating(system, 1.0, u_p=math.inf), omega)
        h_inf = comp_res['rank1_factor']
    if cont.transport:
        trans_res = noise_field.field_csd(
            system, detectors, terms,
            noise_field.propagating(system, 1.0,
                                    u_p=cont.carrier_speed_cm_s), omega)
        h_g = trans_res['rank1_factor']
    unverified = np.zeros(omega.size, dtype=bool)
    checked = np.ones(omega.size, dtype=bool)
    for res in (comp_res, trans_res):
        if res is None:
            continue
        unverified |= res['propagating_unverified']
        checked &= res['exact_route_checked']
    return dict(omega_rad_s=omega, f_hz=omega/spectra.TWO_PI,
                h_inf=h_inf, h_g=h_g,
                records=dict(compression=comp_res, transport=trans_res),
                unverified=unverified, exact_route_all=checked,
                compression=cont.compression, transport=cont.transport)


def _mode_rows(h_inf, h_g, omega: np.ndarray, compression: bool,
               transport: bool):
    """Validate the caller-supplied transfer rows against the components
    on: (h_inf_checked, h_g_checked, D). h_inf and h_g are (F, D)
    complex arrays, finite, with F the omega grid size (a single-frequency
    (D,) row is accepted when F == 1)."""
    size = omega.size
    rows = []
    d = None
    for given, on, name, component in ((h_inf, compression, 'h_inf',
                                        'compression'),
                                       (h_g, transport, 'h_g', 'transport')):
        if given is None:
            if on:
                raise ValueError(f'{name} is required when the {component} '
                                 'component is on (the transfer rows of its '
                                 'rank-1 factor)')
            rows.append(None)
            continue
        if not on:
            raise ValueError(f'{name} passed while the {component} component '
                             'is off (no transfer with it)')
        a = np.asarray(given)
        if a.ndim == 1:
            if size != 1:
                raise ValueError(f'{name} must have shape ({size}, D) on the '
                                 f'omega grid, got {a.shape} (a 1-D row is '
                                 'accepted only at a single omega)')
            a = a[None, :]
        if a.ndim != 2:
            raise ValueError(f'{name} must have shape ({size}, D) on the '
                             f'omega grid, got {a.shape}')
        if d is None:
            d = a.shape[1]
            if d == 0:
                raise ValueError(f'{name} must have at least one detector '
                                 'column (D >= 1)')
        if a.shape != (size, d):
            raise ValueError(f'{name} must have shape ({size}, D) on the '
                             f'omega grid, got {a.shape} (expected '
                             f'({size}, {d}) by the other transfer rows)')
        if not np.all(np.isfinite(a)):
            raise ValueError(f'{name} must be finite at every omega and '
                             'detector')
        rows.append(a)
    if d is None:
        raise ValueError('at least one of h_inf and h_g must be given (the '
                         'continuum has at least one component on)')
    return rows[0], rows[1], d


def _augmented(cont: VoidContinuum, omega: np.ndarray, h_inf, h_g):
    """K_aug (F, 1 + D, Q) and S_q (F, Q) of the continuum at the omega
    axis, with the caller-supplied transfer rows (h_inf, h_g). Channel 0
    is the pressure (K_aug[:, 0, 0] = 1 whatever compression says: the
    delta P mode drives the pressure record), channels 1..D the
    detectors; Q = 2 with the transported option, else 1."""
    h_inf, h_g, d = _mode_rows(h_inf, h_g, omega, cont.compression,
                               cont.transport)
    q = 2 if cont.transport else 1
    kappa = np.zeros((omega.size, 1+d, q), dtype=complex)
    kappa[:, 0, 0] = 1.0
    s_q = np.zeros((omega.size, q))
    s_q[:, 0] = _psd_column(cont.pressure_psd, omega, 'pressure_psd')
    if cont.compression:
        kappa[:, 1:, 0] = -(cont.mean_void_fraction /
                            cont.pressure_abs)*h_inf
    if cont.transport:
        s_q[:, 1] = _psd_column(cont.transport_psd, omega, 'transport_psd')
        low = loop_factor(omega, tau_core_s=cont.tau_core_s,
                          loop_time_s=cont.loop_time_s,
                          return_fraction=cont.return_fraction,
                          loop_law=cont.loop_law,
                          loop_stages=cont.loop_stages)
        kappa[:, 1:, 1] = cont.mean_void_fraction*low[:, None]*h_g
    return kappa, s_q, d, q


def _detector_noise(noise_csd, size: int, n: int, name: str) -> np.ndarray:
    """The detector-noise CSD as a checked (F, n, n) array: (F, n, n) or
    a single (n, n) matrix broadcast over the band."""
    a = np.asarray(noise_csd)
    try:
        a = np.asarray(a, dtype=complex)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a complex (F, {n}, {n}) array or a '
                         f'single ({n}, {n}) matrix') from None
    if a.ndim == 2:
        if a.shape != (n, n):
            raise ValueError(f'{name} must be (F, {n}, {n}) or ({n}, {n}), '
                             f'got {a.shape}')
        a = np.broadcast_to(a, (size, n, n)).copy()
    elif a.ndim == 3:
        if a.shape != (size, n, n):
            raise ValueError(f'{name} must be (F, {n}, {n}) or ({n}, {n}) '
                             f'with F = {size}, got {a.shape}')
    else:
        raise ValueError(f'{name} must be (F, {n}, {n}) or ({n}, {n}), got '
                         f'{a.shape}')
    return spectra.check_csd(a, name)


def continuum_csd(h_inf, h_g, cont: VoidContinuum, omega_rad_s,
                  noise_csd=None) -> dict:
    """The analytic detector CSD of the continuum at the omega axis (rad/s,
    each > 0), built from the rank-1 factors only: the augmented channels
    (pressure first, then the D detectors of the transfer rows) have

        S_aug = sum_q S_q,q k_q k_q^H + S_e,aug      (powers, per mode)

    with K_aug (F, 1 + D, Q) the mode kernel (Q = 2 with the transported
    option, else 1; column 0 drives the pressure channel with unit gain
    and, compression on, the detectors with -(alpha0/P0) h_inf; column 1
    drives the detectors with alpha0 L(omega) h_g), S_q (F, Q) = diag of
    the evaluated pressure and theta PSDs, and S_e,aug the detector noise
    (noise_csd, (F, D, D) or a single (D, D) matrix, checked by
    spectra.check_csd; zero pressure row and column) or 0. The detector
    block of S_aug is S_y. Both S_aug and S_y pass spectra.check_csd
    (refused otherwise).

    Returns f_hz, omega_rad_s, K_aug, S_q, S_aug, S_y, S_e (the detector
    noise block, zeros when none), S_e_aug, detector_noise, apsd,
    coherence, phase (of S_y), apsd_aug, coherence_aug, phase_aug (of
    S_aug), n_detectors, n_modes, channels, pressure_channel,
    pressure_unit, compression, transport, conventions (the module's),
    definition and description (cont.describe())."""
    f, omega = spectra.frequency_axes(omega_rad_s)
    kappa, s_q, d, q = _augmented(cont, omega, h_inf, h_g)
    p = 1 + d
    s_aug = np.zeros((omega.size, p, p), dtype=complex)
    for column in range(q):
        col = kappa[:, :, column]
        s_aug += s_q[:, column, None, None] * (col[:, :, None] *
                                               col.conj()[:, None, :])
    if noise_csd is None:
        s_e = np.zeros((omega.size, d, d), dtype=complex)
    else:
        s_e = _detector_noise(noise_csd, omega.size, d, 'noise_csd')
    s_e_aug = np.zeros((omega.size, p, p), dtype=complex)
    s_e_aug[:, 1:, 1:] = s_e
    s_aug = spectra.check_csd(s_aug + s_e_aug, 'S_aug')
    s_y = spectra.check_csd(s_aug[:, 1:, 1:].copy(), 'the detector block S_y')
    return dict(f_hz=f, omega_rad_s=omega, K_aug=kappa, S_q=s_q, S_aug=s_aug,
                S_y=s_y, S_e=s_e, S_e_aug=s_e_aug,
                detector_noise=noise_csd is not None,
                apsd=spectra.apsd(s_y), coherence=spectra.coherence(s_y),
                phase=spectra.phase(s_y),
                apsd_aug=spectra.apsd(s_aug),
                coherence_aug=spectra.coherence(s_aug),
                phase_aug=spectra.phase(s_aug),
                n_detectors=d, n_modes=q,
                channels=('pressure',)+tuple(range(d)), pressure_channel=0,
                pressure_unit=cont.pressure_unit,
                compression=cont.compression, transport=cont.transport,
                conventions=conventions(),
                definition=('channel 0 is the pressure delta P (unit '
                            f'{cont.pressure_unit}); channels 1..{d} are the '
                            'detectors; S_aug = sum_q S_q,q k_q k_q^H + '
                            'S_e,aug from its mode columns (the modes '
                            'independent, their powers added); the detector '
                            'block of S_aug is S_y; both detector components '
                            'are proportional to alpha0^2 at fixed '
                            'S_P/P0^2 and S_theta'),
                description=cont.describe())


def continuum_records(h_inf_band, h_g_band, cont: VoidContinuum, fs, N,
                      band_hz, seed, *, noise_csd_band=None,
                      verified_band_hz=None, outside: str = 'refuse',
                      unverified=None, provenance=None) -> dict:
    """Gaussian time-domain records of the continuum on the synthesis grid
    of fs Hz, N samples and band_hz (lo, hi) in Hz, the
    synthesis.synthesize_modes two-stage route unchanged: mode records
    x_q (Q rows: delta P, then theta when the transported option is on)
    first, then the detector noise; the pressure record is channel 0 of x
    (and equals x_q[0] bitwise).

    h_inf_band and h_g_band are the transfer rows on the band ((|B|, D),
    finite; None exactly for the component that is off), noise_csd_band
    the detector noise ((|B|, D, D) or a single (D, D) matrix, or None),
    seed a numpy.random.SeedSequence or a nonnegative int, and
    verified_band_hz, outside, unverified, provenance the band and flag
    rules of synthesis (with outside='refuse' a bin below or above the
    verified band or in the unverified mask raises; 'flag' carries the
    flags).

    Returns the synthesize_modes result (x, X, x_q, X_q, X_e, L_q, L_e, K,
    expected_csd, the grid, band, flag, clipping and seed-record fields)
    plus channels (the labels of x's channels: 'pressure' then the
    detector indices), pressure_channel, pressure_unit, K_aug and S_q (the
    band arrays built here; K is their copy in the result), S_e_band (the
    full-band detector-noise array passed to synthesize_modes (1 + D, 1 +
    D) per bin, None when no detector noise) and description
    (cont.describe())."""
    fs_hz, n, f, bins, f_band, flags = synthesis._setup(
        fs, N, band_hz, verified_band_hz, outside, unverified, provenance)
    omega_band = spectra.TWO_PI*f_band
    kappa, s_q, d, q = _augmented(cont, omega_band, h_inf_band, h_g_band)
    s_q_diag = np.zeros((bins.size, q, q))
    s_q_diag[:, np.arange(q), np.arange(q)] = s_q
    if noise_csd_band is None:
        s_e_band = None
    else:
        s_e = _detector_noise(noise_csd_band, bins.size, d, 'noise_csd_band')
        s_e_band = np.zeros((bins.size, 1+d, 1+d), dtype=complex)
        s_e_band[:, 1:, 1:] = s_e
    result = synthesis.synthesize_modes(
        kappa, s_q_diag, s_e_band, fs, N, band_hz, seed,
        verified_band_hz=verified_band_hz, outside=outside,
        unverified=unverified, provenance=provenance)
    channels = ('pressure',)+tuple(range(d))
    return dict(result,
                K_aug=kappa, S_q=s_q, S_e_band=s_e_band, channels=channels,
                detector_channels=tuple(range(d)), pressure_channel=0,
                pressure_unit=cont.pressure_unit, description=cont.describe())


# ---------------------------------------------------------------------------
# P2a: standing localized sources (V8 blockage, V10 standing hot spot)
# ---------------------------------------------------------------------------

def _omega_values(omega, name: str) -> np.ndarray:
    """omega (rad/s) as a real float array of its own shape (a scalar gives
    a 0-d array); complex refused."""
    a = np.asarray(omega)
    if np.iscomplexobj(a) or a.dtype == bool:
        raise ValueError(f'{name}: omega must be real (rad/s)')
    try:
        return np.asarray(a, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f'{name}: omega must be a real number or array '
                         '(rad/s)') from None


class _LorentzianPSD:
    """lorentzian_psd's callable: level/(1 + (omega tau)^2) at omega
    (rad/s), one-sided per Hz; .record holds the law, inputs and
    definition."""
    __slots__ = ('level', 'correlation_time_s', 'record')

    def __init__(self, level: float, correlation_time_s: float):
        self.level = level
        self.correlation_time_s = correlation_time_s
        self.record = dict(
            law='lorentzian', level=level,
            correlation_time_s=correlation_time_s,
            corner_hz=1.0/(spectra.TWO_PI*correlation_time_s),
            definition=('S(omega) = level/(1 + (omega tau)^2), one-sided per '
                        'Hz in the source unit squared; equal to '
                        'spectra.lowpass_csd at corner_hz = 1/(2 pi tau)'))

    def __call__(self, omega_rad_s):
        w = _omega_values(omega_rad_s, 'lorentzian_psd')
        return self.level/(1.0 + (w*self.correlation_time_s)**2)

    def __repr__(self) -> str:
        return (f'lorentzian_psd({self.level!r}, '
                f'{self.correlation_time_s!r})')


class _BandPSD:
    """band_psd's callable: level where f_lo <= omega/(2 pi) <= f_hi (both
    edges included), 0.0 elsewhere; .record holds the law, inputs and
    definition."""
    __slots__ = ('level', 'f_lo_hz', 'f_hi_hz', 'record')

    def __init__(self, level: float, f_lo_hz: float, f_hi_hz: float):
        self.level = level
        self.f_lo_hz = f_lo_hz
        self.f_hi_hz = f_hi_hz
        self.record = dict(
            law='band', level=level, f_lo_hz=f_lo_hz, f_hi_hz=f_hi_hz,
            definition=('S(omega) = level where f_lo_hz <= omega/(2 pi) <= '
                        'f_hi_hz (both edges included), 0 elsewhere; '
                        'one-sided per Hz in the source unit squared'))

    def __call__(self, omega_rad_s):
        f = _omega_values(omega_rad_s, 'band_psd')/spectra.TWO_PI
        inside = (f >= self.f_lo_hz) & (f <= self.f_hi_hz)
        return np.where(inside, self.level, 0.0)

    def __repr__(self) -> str:
        return (f'band_psd({self.level!r}, {self.f_lo_hz!r}, '
                f'{self.f_hi_hz!r})')


def lorentzian_psd(level, correlation_time_s) -> _LorentzianPSD:
    """The Lorentzian source spectrum S(omega) = level/(1 + (omega tau)^2)
    (one-sided per Hz, the source's amplitude unit squared; omega in rad/s),
    equal to spectra.lowpass_csd at corner_hz = 1/(2 pi tau). level finite
    and >= 0, tau = correlation_time_s finite and > 0 (ValueError naming the
    input otherwise). Returns a callable of omega with a .record dict (law,
    inputs, corner_hz, definition)."""
    lv = _nonnegative_real(level, 'level')
    tau = _positive_real(correlation_time_s, 'correlation_time_s')
    return _LorentzianPSD(lv, tau)


def band_psd(level, f_lo_hz, f_hi_hz) -> _BandPSD:
    """The band-limited white source spectrum: level where f_lo_hz <=
    omega/(2 pi) <= f_hi_hz (both edges included), 0.0 elsewhere (one-sided
    per Hz, the source's amplitude unit squared). level finite and >= 0;
    0 <= f_lo_hz < f_hi_hz, both finite (ValueError naming the input
    otherwise). Returns a callable of omega (rad/s) with a .record dict."""
    lv = _nonnegative_real(level, 'level')
    lo = _nonnegative_real(f_lo_hz, 'f_lo_hz')
    hi = _real_number(f_hi_hz, 'f_hi_hz')
    if not lo < hi:
        raise ValueError(f'band_psd needs f_lo_hz < f_hi_hz, got f_lo_hz = '
                         f'{lo!r}, f_hi_hz = {hi!r}')
    return _BandPSD(lv, lo, hi)


def _psd_describe(psd) -> dict:
    if callable(psd):
        record = getattr(psd, 'record', None)
        if isinstance(record, dict):
            return dict(record)
        return dict(law='callable', callable=repr(psd),
                    definition='the caller\'s callable of omega (rad/s), '
                               'one-sided per Hz')
    return dict(law='white', level=psd,
                definition='S(omega) = level at every omega, one-sided per Hz')


_SHAPE_INPUTS = dict(window=('x_lo_cm', 'x_hi_cm'),
                     gaussian=('x0_cm', 'width_cm'),
                     explicit=('values',))
_SHAPE_DEFINITIONS = dict(
    window=('the overlap fraction of each cell with [x_lo_cm, x_hi_cm] '
            '(noise_sim.window(...).cell_values); not normalized'),
    gaussian=('exp(-(x_c - x0)^2/(2 width^2)) sampled at the cell centers x_c, '
              'not a cell average (noise_sim.gaussian(...).cell_values, '
              'perturbations.gaussian_bump); peak 1, not normalized'),
    explicit=('the caller\'s finite real value per cell '
              '(noise_sim.explicit(...).cell_values); not normalized'))


@dataclasses.dataclass(frozen=True, eq=False)
class LocalizedSource:
    """A standing localized source p(x, omega) = q(omega) s(x): one real
    scalar strength process q with one-sided per-Hz PSD psd (a nonnegative
    scalar, or a callable of omega such as lorentzian_psd or band_psd) in
    amplitude_unit^2/Hz, and a fixed real spatial factor s of shape
    LOCALIZED_SHAPES. Build it with localized_source(), which validates
    every input (direct construction runs the same validation)."""
    name: str
    kind: str
    psd: object
    amplitude_unit: str
    shape: str
    x_lo_cm: object = None
    x_hi_cm: object = None
    x0_cm: object = None
    width_cm: object = None
    values: object = None

    def __post_init__(self):
        name = self.name
        if not isinstance(name, str) or not name:
            raise ValueError(f'source name must be a nonempty string, got '
                             f'{name!r}')
        if self.kind not in LOCALIZED_KINDS:
            raise ValueError(f'source {name!r}: kind must be one of '
                             f'{LOCALIZED_KINDS}, got {self.kind!r}')
        if isinstance(self.psd, (str, bytes)):
            raise ValueError(f'source {name!r}: psd must be a nonnegative scalar '
                             '(white) or a callable of omega (lorentzian_psd, '
                             'band_psd or the caller\'s); unknown law '
                             f'{self.psd!r}')
        psd = _check_psd_arg(self.psd, f'source {name!r} psd', none_ok=False)
        unit = self.amplitude_unit
        if not isinstance(unit, str) or not unit:
            raise ValueError(f'source {name!r}: amplitude_unit must be a '
                             f'nonempty string, got {unit!r}')
        if self.shape not in LOCALIZED_SHAPES:
            raise ValueError(f'source {name!r}: shape must be one of '
                             f'{LOCALIZED_SHAPES}, got {self.shape!r}')
        need = _SHAPE_INPUTS[self.shape]
        every = ('x_lo_cm', 'x_hi_cm', 'x0_cm', 'width_cm', 'values')
        missing = [k for k in need if getattr(self, k) is None]
        if missing:
            raise ValueError(f'source {name!r}: shape {self.shape!r} needs '
                             f'{list(need)}; missing {missing}')
        extra = [k for k in every if k not in need
                 and getattr(self, k) is not None]
        if extra:
            raise ValueError(f'source {name!r}: shape {self.shape!r} takes only '
                             f'{list(need)}; superfluous {extra}')
        fields = dict(psd=psd)
        if self.shape == 'window':
            lo = _nonnegative_real(self.x_lo_cm, f'source {name!r} x_lo_cm')
            hi = _real_number(self.x_hi_cm, f'source {name!r} x_hi_cm')
            if not lo < hi:
                raise ValueError(f'source {name!r}: window needs x_lo_cm < '
                                 f'x_hi_cm, got [{lo!r}, {hi!r}]')
            fields.update(x_lo_cm=lo, x_hi_cm=hi)
        elif self.shape == 'gaussian':
            fields.update(
                x0_cm=_real_number(self.x0_cm, f'source {name!r} x0_cm'),
                width_cm=_positive_real(self.width_cm,
                                        f'source {name!r} width_cm'))
        else:
            v = np.asarray(self.values)
            if np.iscomplexobj(v):
                raise ValueError(f'source {name!r}: explicit values must be '
                                 'real (one real value per cell)')
            if v.dtype == bool or v.dtype == object:
                raise ValueError(f'source {name!r}: explicit values must be '
                                 'real numbers')
            try:
                v = np.array(v, dtype=float)
            except (TypeError, ValueError):
                raise ValueError(f'source {name!r}: explicit values must be '
                                 'real numbers') from None
            if v.ndim != 1 or v.size == 0:
                raise ValueError(f'source {name!r}: explicit values must be a '
                                 f'nonempty 1-D array, got shape {v.shape}')
            if not np.all(np.isfinite(v)):
                raise ValueError(f'source {name!r}: explicit values must be '
                                 'finite')
            if not np.any(v != 0.0):
                raise ValueError(f'source {name!r}: explicit values are all '
                                 'zero (a zero-forcing shape)')
            v.setflags(write=False)
            fields.update(values=v)
        for key, value in fields.items():
            object.__setattr__(self, key, value)

    def psd_column(self, omega_rad_s) -> np.ndarray:
        """The strength PSD S_q at the omega axis (rad/s, each > 0) as a
        (F,) finite nonnegative column (ValueError otherwise, naming the
        source)."""
        omega = spectra.frequency_axes(omega_rad_s)[1]
        return _psd_column(self.psd, omega, f'source {self.name!r} psd')

    def noise_sim_shape(self):
        """The noise_sim.Shape of this source (noise_sim.window, gaussian or
        explicit); noise_sim is imported here, not at module level."""
        import msrnoise.noise_sim as noise_sim
        if self.shape == 'window':
            return noise_sim.window(self.x_lo_cm, self.x_hi_cm)
        if self.shape == 'gaussian':
            return noise_sim.gaussian(self.x0_cm, self.width_cm)
        return noise_sim.explicit(self.values)

    def describe(self) -> dict:
        """Every input with its grounding status: the strength (its PSD
        level), spectrum, position and extent are labeled assumptions (no kb
        card gives a value), with the literature pointers."""
        shape = dict(kind=self.shape, definition=_SHAPE_DEFINITIONS[self.shape])
        if self.shape == 'window':
            shape.update(x_lo_cm=self.x_lo_cm, x_hi_cm=self.x_hi_cm)
        elif self.shape == 'gaussian':
            shape.update(x0_cm=self.x0_cm, width_cm=self.width_cm)
        else:
            shape.update(values=self.values.tolist(),
                         n_values=int(self.values.size))
        status = 'labeled assumption'
        return dict(
            name=self.name,
            kind=dict(value=self.kind,
                      note=('absorber: V8, a blockage as an absorber of '
                            'variable strength' if self.kind == 'absorber'
                            else 'hot_spot: V10, a standing hot spot (a '
                                 'prescribed salt temperature, not driven by '
                                 'the flux)')),
            amplitude_unit=dict(value=self.amplitude_unit,
                                note='a recorded label; not checked against '
                                     'the terms'),
            strength=dict(status=status, psd=_psd_describe(self.psd),
                          note='the strength PSD level, in amplitude_unit^2/Hz'),
            spectrum=dict(status=status, psd=_psd_describe(self.psd),
                          note='the spectral law of the strength process'),
            position=dict(status=status, shape=shape),
            extent=dict(status=status, shape=shape),
            shape=shape,
            literature=dict(_LOCALIZED_LITERATURE),
            model=('p(x, omega) = q(omega) s(x): one real scalar strength '
                   'process, coherent in space (rank 1)'))


def localized_source(name, *, kind, psd, amplitude_unit, shape, x_lo_cm=None,
                     x_hi_cm=None, x0_cm=None, width_cm=None,
                     values=None) -> LocalizedSource:
    """Build a LocalizedSource (every argument but name keyword-only, every
    one validated; ValueError naming the input otherwise).

    kind in LOCALIZED_KINDS ('absorber' or 'hot_spot'); psd a nonnegative
    finite scalar (white) or a callable of omega (lorentzian_psd, band_psd
    or the caller's; evaluated and checked at each omega grid);
    amplitude_unit a nonempty recorded label ('relative', '1/cm', 'K', ...;
    not checked against the terms); shape in LOCALIZED_SHAPES with exactly
    its inputs: 'window' x_lo_cm, x_hi_cm (finite, 0 <= x_lo < x_hi; inside
    the slab, checked on the slab); 'gaussian' x0_cm (finite) and width_cm
    (finite, > 0); 'explicit' values, a finite real 1-D array, not all zero
    (its length is checked on the slab)."""
    return LocalizedSource(name=name, kind=kind, psd=psd,
                           amplitude_unit=amplitude_unit, shape=shape,
                           x_lo_cm=x_lo_cm, x_hi_cm=x_hi_cm, x0_cm=x0_cm,
                           width_cm=width_cm, values=values)


def _group_derivatives(value, G: int, name: str) -> np.ndarray:
    """A derivative input as (G,) floats: a real scalar (every group) or one
    real finite value per group; None is zero."""
    if value is None:
        return np.zeros(G)
    a = np.asarray(value)
    if np.iscomplexobj(a) or a.dtype == bool or a.dtype == object:
        raise ValueError(f'{name} must be real (a scalar or one value per group)')
    try:
        a = np.array(a, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a real scalar or one value per '
                         'group') from None
    if a.ndim == 0:
        a = np.full(G, float(a))
    if a.shape != (G,):
        raise ValueError(f'{name} has shape {a.shape} for G = {G} groups (a '
                         'scalar for every group or one value per group)')
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be finite')
    return a


def hot_spot_terms(system, *, form, alpha_per_K=None, sigma_a_per_cm_K=None,
                   nu_sigma_f_per_cm_K=None, channels=None,
                   expansion_per_K=None, c_a=1.0, c_f=1.0,
                   c_r=1.0) -> tuple:
    """The element terms of a standing hot spot per kelvin of salt
    temperature (P2a, L3; owner OQ-B2), exactly one form per call:

    * 'production' (alpha_per_K, finite and nonzero, 1/K): one relative
      fission term, weight 1 on every group with nu_sigma_f > 0, coefficient
      alpha_per_K (dnu_sigma_f,g = alpha nu_sigma_f,g dT, the default channel
      form of msrnoise.feedback);
    * 'derivative': sigma_a_per_cm_K and nu_sigma_f_per_cm_K (1/(cm K); a
      scalar for every group or one value per group; None is zero; not both
      all zero), as '1/cm' absorption and fission terms whose group weights
      are the derivatives and whose coefficient is 1.0 (a term whose
      derivatives are all zero is omitted); or channels=, a
      feedback.DerivativeChannels whose graphite arrays are all exactly
      zero (refused otherwise: the graphite follows the salt only in P2b),
      whose salt rows give the derivatives;
    * 'expansion' (expansion_per_K = beta_V > 0, 1/K): a temperature rise
      acts as a void of fraction beta_V dT, noise_field.void_terms(system,
      c_a=beta_V c_a, c_f=beta_V c_f, c_r=beta_V c_r) (removal included for
      G >= 2 with c_r != 0).

    No delta D. The inputs of another form, and c_a, c_f, c_r other than
    1.0 outside 'expansion', are refused (ValueError naming the input);
    msrnoise.noise_sim and noise_field (and feedback for channels=) are
    imported here only."""
    import msrnoise.noise_sim as _noise_sim
    _noise_sim.refuse_cell_system(system, 'void_noise.hot_spot_terms')
    if isinstance(form, (list, tuple, set, frozenset)):
        raise ValueError(f'form takes exactly one of {HOT_SPOT_FORMS}, got '
                         f'{form!r}')
    if form not in HOT_SPOT_FORMS:
        raise ValueError(f'form must be one of {HOT_SPOT_FORMS}, got {form!r}')
    import msrnoise.noise_sim as noise_sim
    import msrnoise.noise_field as noise_field
    owner = dict(alpha_per_K='production', sigma_a_per_cm_K='derivative',
                 nu_sigma_f_per_cm_K='derivative', channels='derivative',
                 expansion_per_K='expansion')
    given = dict(alpha_per_K=alpha_per_K, sigma_a_per_cm_K=sigma_a_per_cm_K,
                 nu_sigma_f_per_cm_K=nu_sigma_f_per_cm_K, channels=channels,
                 expansion_per_K=expansion_per_K)
    other = [k for k, v in given.items() if v is not None and owner[k] != form]
    if other:
        raise ValueError(f'hot-spot form {form!r} takes none of {other} (inputs '
                         f'of the form(s) {sorted({owner[k] for k in other})}; '
                         'exactly one form per call)')
    if form != 'expansion':
        for key, value in (('c_a', c_a), ('c_f', c_f), ('c_r', c_r)):
            if isinstance(value, (bool, np.bool_)) or value != 1.0:
                raise ValueError(f'{key} applies to the \'expansion\' form only; '
                                 f'form {form!r} got {key} = {value!r}')
    G = system.G
    if form == 'production':
        if alpha_per_K is None:
            raise ValueError("the 'production' form needs alpha_per_K (1/K)")
        alpha = _real_number(alpha_per_K, 'alpha_per_K')
        if alpha == 0.0:
            raise ValueError('alpha_per_K must be nonzero (a zero coefficient '
                             'gives no term)')
        nsf = system.group_values('nu_sigma_f')
        weights = tuple(1.0 if v > 0 else 0.0 for v in nsf)
        if not any(weights):
            raise ValueError("the 'production' form needs a group with "
                             'nu_sigma_f > 0 (the system has none)')
        return (noise_sim.Term('fission', noise_sim.uniform(), weights,
                               noise_sim.RELATIVE, alpha),)
    if form == 'derivative':
        if channels is not None:
            if sigma_a_per_cm_K is not None or nu_sigma_f_per_cm_K is not None:
                raise ValueError('channels= and sigma_a_per_cm_K / '
                                 'nu_sigma_f_per_cm_K are exclusive (one '
                                 'source of the derivatives)')
            import msrnoise.feedback as feedback
            if not isinstance(channels, feedback.DerivativeChannels):
                raise ValueError('channels must be a feedback.DerivativeChannels, '
                                 f'got {type(channels).__name__}')
            for key in ('sigma_a_graphite_per_cm_K',
                        'nu_sigma_f_graphite_per_cm_K'):
                if np.any(np.asarray(getattr(channels, key)) != 0.0):
                    raise ValueError(f'channels.{key} must be all exactly zero: '
                                     'a standing hot spot has no graphite '
                                     'temperature (the graphite follows the '
                                     'salt only in P2b)')
            d_sa, d_nsf = channels.derivatives(system)
            d_sa, d_nsf = np.array(d_sa[0], dtype=float), np.array(d_nsf[0],
                                                                    dtype=float)
        else:
            if sigma_a_per_cm_K is None and nu_sigma_f_per_cm_K is None:
                raise ValueError("the 'derivative' form needs sigma_a_per_cm_K "
                                 'and/or nu_sigma_f_per_cm_K, or channels=')
            d_sa = _group_derivatives(sigma_a_per_cm_K, G, 'sigma_a_per_cm_K')
            d_nsf = _group_derivatives(nu_sigma_f_per_cm_K, G,
                                       'nu_sigma_f_per_cm_K')
        terms = []
        if np.any(d_sa != 0.0):
            terms.append(noise_sim.Term(
                'absorption', noise_sim.uniform(),
                tuple(float(v) for v in d_sa), noise_sim.CROSS_SECTION_UNIT,
                1.0))
        if np.any(d_nsf != 0.0):
            terms.append(noise_sim.Term(
                'fission', noise_sim.uniform(),
                tuple(float(v) for v in d_nsf), noise_sim.CROSS_SECTION_UNIT,
                1.0))
        if not terms:
            raise ValueError("the 'derivative' form needs a nonzero derivative: "
                             'sigma_a_per_cm_K and nu_sigma_f_per_cm_K are both '
                             'all zero')
        return tuple(terms)
    if expansion_per_K is None:
        raise ValueError("the 'expansion' form needs expansion_per_K = beta_V "
                         '(1/K, > 0)')
    beta_v = _positive_real(expansion_per_K, 'expansion_per_K')
    ca = _real_number(c_a, 'c_a')
    cf = _real_number(c_f, 'c_f')
    cr = _real_number(c_r, 'c_r')
    return noise_field.void_terms(system, c_a=beta_v*ca, c_f=beta_v*cf,
                                  c_r=beta_v*cr)


def _shape_cells(system, source: LocalizedSource, omega0: float) -> np.ndarray:
    """The source's spatial factor on the slab, (n,) real: the noise_sim
    shape's cell_values (window and explicit length checked first, naming
    the source; a gaussian whose cell values are all zero is refused, as an
    all-zero explicit shape is)."""
    mesh = system.mesh
    if source.shape == 'window':
        length = float(mesh.length)
        if not source.x_hi_cm <= length:
            raise ValueError(f'source {source.name!r}: window [{source.x_lo_cm!r}, '
                             f'{source.x_hi_cm!r}] cm lies outside the slab '
                             f'[0, {length!r}] cm')
    elif source.shape == 'explicit':
        if source.values.shape != (mesh.n_cells,):
            raise ValueError(f'source {source.name!r}: explicit values have '
                             f'{source.values.size} entries for '
                             f'{mesh.n_cells} cells')
    s = np.array(source.noise_sim_shape().cell_values(system, omega0),
                 dtype=float)
    if source.shape == 'gaussian' and not np.any(s != 0.0):
        raise ValueError(f'source {source.name!r}: gaussian (x0_cm='
                         f'{source.x0_cm!r}, width_cm={source.width_cm!r}) '
                         'cell values on the slab are all zero (a '
                         'zero-forcing shape)')
    return s


def slab_localized_transfers(system, detectors, terms, source,
                             omega_rad_s) -> dict:
    """The detector transfer of a standing localized source on a 1-D slab
    (flowing or stagnant noise_sim system) at the omega axis (rad/s, each
    > 0):

        h(omega) = K_T(omega) s,  K_T = noise_field.element_kernel(system,
        detectors, terms, omega) (D, n),

    s = shape_cells, the source's noise_sim shape cell_values (one value per
    cell, not normalized). terms are element terms (noise_sim.Term of
    uniform shape and noise_field.RemovalTerm, one amplitude unit; e.g.
    hot_spot_terms(...) or a relative absorption term for a blockage).

    Returns h (F, D) complex, shape_cells (n,), omega_rad_s, f_hz,
    below_verified_band and above_verified_band (spectra.band_flags against
    system.verified_band_rad_s), verified_band_rad_s, exact_route_checked
    (F,) all False (no exact route covers standing localized sources) with
    exact_route_note, and the source, terms, detectors and system
    descriptions. noise_sim and noise_field are imported here only."""
    import msrnoise.noise_sim as _noise_sim
    _noise_sim.refuse_cell_system(system, 'void_noise.slab_localized_transfers')
    if not isinstance(source, LocalizedSource):
        raise ValueError('source must be a LocalizedSource (localized_source())'
                         f', got {type(source).__name__}')
    import msrnoise.noise_field as noise_field
    omega = spectra.frequency_axes(omega_rad_s)[1]
    try:
        detectors = tuple(detectors)
        terms = tuple(terms)
    except TypeError:
        raise ValueError('detectors and terms must be sequences') from None
    s = _shape_cells(system, source, float(omega[0]))
    h = np.empty((omega.size, len(detectors)), dtype=complex)
    for i, w in enumerate(omega):
        k_t = noise_field.element_kernel(system, detectors, terms, float(w))
        h[i] = k_t @ s
    flags = spectra.band_flags(omega, system.verified_band_rad_s)
    return dict(h=h, shape_cells=s, omega_rad_s=omega,
                f_hz=omega/spectra.TWO_PI,
                verified_band_rad_s=tuple(system.verified_band_rad_s), **flags,
                exact_route_checked=np.zeros(omega.size, dtype=bool),
                exact_route_note=_LOCALIZED_EXACT_ROUTE_NOTE,
                source=source.describe(),
                terms=[t.describe() for t in terms],
                detectors=[d.describe(system) for d in detectors],
                system=system.describe(),
                definition='h(omega) = element_kernel(system, detectors, '
                           'terms, omega) @ shape_cells')


def _check_sources(sources) -> tuple:
    """A nonempty sequence of LocalizedSource, PlumeSource (P2b), FlowSource
    (P2c) or DiskFlowSource (P2d) with unique names."""
    kinds = (LocalizedSource, PlumeSource, FlowSource, DiskFlowSource)
    if isinstance(sources, kinds):
        sources = (sources,)
    try:
        sources = tuple(sources)
    except TypeError:
        raise ValueError('sources must be a sequence of LocalizedSource, '
                         'PlumeSource, FlowSource or DiskFlowSource') from None
    if not sources or not all(isinstance(s, kinds) for s in sources):
        raise ValueError('sources must be a nonempty sequence of '
                         'LocalizedSource (localized_source()), PlumeSource '
                         '(plume_source()), FlowSource (flow_source()) or '
                         'DiskFlowSource (disk_flow_source())')
    names = [s.name for s in sources]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f'source names must be unique; duplicated: {dup}')
    return sources


def _transfer_stack(h, q: int, size: int, name: str) -> np.ndarray:
    """The per-source transfers as a finite complex (Q, F, D) array: a
    (Q, F, D) array or a sequence of Q (F, D) arrays, F the omega (or band)
    size, D >= 1."""
    if isinstance(h, (list, tuple)):
        try:
            parts = [np.asarray(a) for a in h]
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be numeric') from None
        shapes = {a.shape for a in parts}
        if len(parts) != q or len(shapes) != 1:
            raise ValueError(f'{name} must be ({q}, {size}, D) or {q} arrays of '
                             f'shape ({size}, D), got shapes '
                             f'{[a.shape for a in parts]}')
        a = np.stack(parts)
    else:
        a = np.asarray(h)
    if a.dtype == bool or a.dtype == object or not (
            np.issubdtype(a.dtype, np.number)):
        raise ValueError(f'{name} must be a numeric (Q, F, D) array')
    if a.ndim != 3 or a.shape[0] != q or a.shape[1] != size or a.shape[2] < 1:
        raise ValueError(f'{name} must have shape ({q}, {size}, D) with D >= 1 '
                         f'(one (F, D) transfer per source), got {a.shape}')
    a = np.array(a, dtype=complex)
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be finite at every source, omega and '
                         'detector')
    return a


def _hermitian_outer(g: np.ndarray) -> np.ndarray:
    """g g^H per frequency, (F, P) -> (F, P, P), exactly Hermitian: the upper
    triangle g_i conj(g_j), the lower its conjugate, the diagonal the real
    |g_i|^2."""
    t = g[:, :, None]*g.conj()[:, None, :]
    p = g.shape[1]
    iu0, iu1 = np.triu_indices(p, 1)
    t[:, iu1, iu0] = t[:, iu0, iu1].conj()
    d = np.arange(p)
    t[:, d, d] = g.real**2 + g.imag**2
    return t


def _source_columns(sources, omega: np.ndarray) -> np.ndarray:
    """S_q (F, Q): each source's PSD at the omega axis."""
    return np.stack([s.psd_column(omega) for s in sources], axis=1)


def localized_csd(h, sources, omega_rad_s, noise_csd=None) -> dict:
    """The detector CSD of Q independent standing localized sources at the
    omega axis (rad/s, each > 0), from the rank-1 factors only:

        S_y = sum_q g_q g_q^H + S_e,  g_q = sqrt(S_q) h_q,

    each term exactly Hermitian (powers add, never amplitudes). h: (Q, F, D)
    or a sequence of Q (F, D) transfers (finite; e.g. the h of
    slab_localized_transfers, slab_plume_transfers, channel_flow_transfers
    or rz_flow_transfers, or the caller's), in the order of sources
    (LocalizedSource, PlumeSource, FlowSource or DiskFlowSource, unique
    names);
    noise_csd the detector noise ((F, D, D)
    or a single (D, D) matrix, checked by spectra.check_csd) or None.

    Returns f_hz, omega_rad_s, S_y (checked by spectra.check_csd), S_e
    (zeros when none), factors (Q, F, D) the g_q, S_q (F, Q), h (Q, F, D),
    apsd, coherence, phase (of S_y), n_sources, n_detectors, sources (the
    names), detector_noise, conventions, definition and descriptions."""
    f, omega = spectra.frequency_axes(omega_rad_s)
    sources = _check_sources(sources)
    q = len(sources)
    hq = _transfer_stack(h, q, omega.size, 'h')
    d = hq.shape[2]
    s_q = _source_columns(sources, omega)
    factors = np.sqrt(s_q).T[:, :, None]*hq
    s_y = np.zeros((omega.size, d, d), dtype=complex)
    for k in range(q):
        s_y += _hermitian_outer(factors[k])
    if noise_csd is None:
        s_e = np.zeros((omega.size, d, d), dtype=complex)
    else:
        s_e = _detector_noise(noise_csd, omega.size, d, 'noise_csd')
        s_y = s_y + s_e
    s_y = spectra.check_csd(s_y, 'S_y')
    return dict(f_hz=f, omega_rad_s=omega, S_y=s_y, S_e=s_e, factors=factors,
                S_q=s_q, h=hq, apsd=spectra.apsd(s_y),
                coherence=spectra.coherence(s_y), phase=spectra.phase(s_y),
                n_sources=q, n_detectors=d,
                sources=tuple(s.name for s in sources),
                detector_noise=noise_csd is not None,
                conventions=conventions(),
                definition=('S_y = sum_q g_q g_q^H + S_e, g_q = sqrt(S_q) h_q '
                            '(independent sources; each term exactly '
                            'Hermitian; powers add)'),
                descriptions=[s.describe() for s in sources])


def localized_records(h_band, sources, fs, N, band_hz, seed, *,
                      noise_csd_band=None, factor: str = 'cholesky',
                      verified_band_hz=None, outside: str = 'refuse',
                      unverified=None, provenance=None) -> dict:
    """Gaussian time-domain records of Q independent standing localized
    sources and D detectors on the synthesis grid of fs Hz, N samples and
    band_hz (lo, hi) in Hz, in one synthesis.synthesize_csd call:

        channels 0..Q-1 the source strengths (unit of each source),
        Q..Q+D-1 the detectors;
        S_aug = sum_q S_q k_q k_q^H + (0 (+) S_e),  k_q = (e_q; h_q),

    built from the factors sqrt(S_q) k_q, each term exactly Hermitian (the
    detector block equals localized_csd's S_y on the band). h_band: (Q, |B|,
    D) or Q arrays (|B|, D) on the band bins; sources LocalizedSource,
    PlumeSource (P2b; channel unit 'K'), FlowSource (P2c) or DiskFlowSource
    (P2d) (channel unit 'cm/s'); noise_csd_band the detector
    noise ((|B|, D, D) or (D, D)) or None; seed a numpy.random.SeedSequence
    or a nonnegative int.

    factor 'cholesky' (default; owner 2026-11-07, OQ-B5) needs S_aug
    positive definite: refused before the call (ValueError naming the
    source or the detector and the first band bin) when any S_q is not > 0
    at a band bin or any detector's noise level Re S_e,dd is not > 0 at a
    band bin (no detector noise counts as 0); factor='eigh' is the opt-in
    and takes those cases. verified_band_hz, outside, unverified and
    provenance follow synthesis.

    Returns the synthesize_csd result (x (Q + D, N), X, L, factor, grid,
    band, flags, seed record, ...) plus channels (('q:<name>', ..., 0, ...,
    D - 1)), source_channels, detector_channels, units, S_aug (|B|, Q + D,
    Q + D), S_q (|B|, Q), h (Q, |B|, D), S_e_band (None without detector
    noise) and descriptions."""
    _, _, _, bins, f_band, _ = synthesis._setup(
        fs, N, band_hz, verified_band_hz, outside, unverified, provenance)
    if not isinstance(factor, str) or factor not in synthesis.FACTORS:
        raise ValueError(f'factor must be one of {synthesis.FACTORS}, got '
                         f'{factor!r}')
    sources = _check_sources(sources)
    q = len(sources)
    hq = _transfer_stack(h_band, q, bins.size, 'h_band')
    d = hq.shape[2]
    omega_band = spectra.TWO_PI*f_band
    s_q = _source_columns(sources, omega_band)
    if noise_csd_band is None:
        s_e = None
    else:
        s_e = _detector_noise(noise_csd_band, bins.size, d, 'noise_csd_band')
    if factor == 'cholesky':
        for k, src in enumerate(sources):
            bad = np.flatnonzero(~(s_q[:, k] > 0))
            if bad.size:
                i = int(bad[0])
                raise ValueError(
                    f"factor='cholesky' needs every source PSD > 0 on the band: "
                    f'source {src.name!r} has S_q = {float(s_q[i, k])!r} at band bin '
                    f'j = {int(bins[i])} (f = {f_band[i]:.9g} Hz); pass '
                    "factor='eigh' to synthesize anyway")
        if s_e is None:
            raise ValueError(
                "factor='cholesky' needs detector noise > 0 on the band: "
                'detector 0 has noise level 0 at band bin j = '
                f'{int(bins[0])} (f = {f_band[0]:.9g} Hz; noise_csd_band is '
                "None); pass noise_csd_band or factor='eigh'")
        levels = np.real(np.diagonal(s_e, axis1=1, axis2=2))
        for j in range(d):
            bad = np.flatnonzero(~(levels[:, j] > 0))
            if bad.size:
                i = int(bad[0])
                raise ValueError(
                    "factor='cholesky' needs detector noise > 0 on the band: "
                    f'detector {j} has noise level {float(levels[i, j])!r} at band '
                    f'bin j = {int(bins[i])} (f = {f_band[i]:.9g} Hz); pass '
                    "factor='eigh' to synthesize anyway")
    root = np.sqrt(s_q)
    p = q + d
    s_aug = np.zeros((bins.size, p, p), dtype=complex)
    for k in range(q):
        g = np.zeros((bins.size, p), dtype=complex)
        g[:, k] = root[:, k]
        g[:, q:] = root[:, k, None]*hq[k]
        s_aug += _hermitian_outer(g)
    if s_e is not None:
        s_aug[:, q:, q:] = s_aug[:, q:, q:] + s_e
    result = synthesis.synthesize_csd(
        s_aug, fs, N, band_hz, seed, verified_band_hz=verified_band_hz,
        outside=outside, unverified=unverified, provenance=provenance,
        factor=factor)
    channels = tuple(f'q:{s.name}' for s in sources) + tuple(range(d))
    units = (tuple(s.amplitude_unit for s in sources) +
             ('detector response (the unit of h times its source unit)',)*d)
    return dict(result, channels=channels, source_channels=tuple(range(q)),
                detector_channels=tuple(range(q, q+d)), units=units,
                S_aug=s_aug, S_q=s_q, h=hq, S_e_band=s_e,
                n_sources=q, n_detectors=d,
                descriptions=[s.describe() for s in sources])


# ---------------------------------------------------------------------------
# P2b: the salt-carried hot spot (V10 plume) with heat exchange
# ---------------------------------------------------------------------------

PLUME_SERIES_RADIUS = 0.5
"""|z| below which the plume's E1(z) = (1 - exp(-z))/z is summed by its
series (21 terms, degree 20, truncation below 1e-25 relative); at and above it the
plain form (1 - exp(-z))/z (cancellation at most about 3e-16 relative for
|z| >= 0.5, Re z >= 0)."""

_PLUME_SERIES_TERMS = 20

_PLUME_EXACT_ROUTE_NOTE = (
    'salt-carried plume: partial windows (x_s > 0) and exchange-decayed '
    'patterns are not exact-route checked (`EXACT_ROUTE_NOT_CHECKED`); '
    'exact_route_checked is False at every omega by construction')

PLUME_THERMAL_NOTE = ('analytic transport: no upwind damping; compare '
                      '`feedback.thermal_omega_res`; for fission terms '
                      '(the delayed-neutron source riding the plume) the '
                      'bound is `noise_sim.advected_omega_res` '
                      '(`noise_field.field_csd` flags `propagating_unverified` '
                      'above it)')
"""The thermal_note of slab_plume_transfers: the plume is the continuum
solution of msrnoise.feedback's salt and graphite rows, which feedback
discretizes first-order upwind (damped above omega_T)."""

_PLUME_TRANSPORT_LAW = (
    'T(x, omega) = T_s exp(-kappa (x - x_s)) for x >= x_s, 0 upstream; '
    'kappa = (i omega/u)(1 + a_f/(i omega + a_g)), a_f = hA/M_f, a_g = hA/M_g; '
    'graphite Gamma = T a_g/(i omega + a_g): the continuum limit of '
    'msrnoise.feedback\'s salt and graphite rows (single pass, no loop return '
    'of the temperature, uniform exchange, no axial conduction)')


def _plume_rates(salt_speed_cm_s, exchange_salt_per_s, exchange_graphite_per_s,
                 core_length_cm=None, x_s_cm=None):
    """Validated (u, a_f, a_g[, L, x_s]) of a plume (ValueError naming the
    input)."""
    u = _positive_real(salt_speed_cm_s, 'salt_speed_cm_s')
    a_f = _nonnegative_real(exchange_salt_per_s, 'exchange_salt_per_s')
    a_g = _nonnegative_real(exchange_graphite_per_s, 'exchange_graphite_per_s')
    if a_f > 0 and not a_g > 0:
        raise ValueError(f'exchange_salt_per_s = {a_f!r} > 0 needs '
                         'exchange_graphite_per_s > 0 (with a_g = 0 the '
                         'graphite would have no heat capacity), got '
                         f'{a_g!r}')
    if core_length_cm is None:
        return u, a_f, a_g
    length = _positive_real(core_length_cm, 'core_length_cm')
    x_s = _real_number(x_s_cm, 'x_s_cm')
    if not 0.0 <= x_s < length:
        raise ValueError(f'x_s_cm must lie in [0, core_length_cm) = [0, '
                         f'{length!r}) cm, got {x_s!r}')
    return u, a_f, a_g, length, x_s


def _decay(omega: np.ndarray, u: float, a_f: float, a_g: float) -> np.ndarray:
    """kappa(omega) = (i omega/u)(1 + a_f/(i omega + a_g)) (1/cm)."""
    s = 1j*omega
    return (s/u)*(1.0+a_f/(s+a_g))


def _graphite(omega: np.ndarray, a_g: float) -> np.ndarray:
    """a_g/(i omega + a_g): graphite temperature per kelvin of salt."""
    return a_g/(1j*omega+a_g)


def _plume_e1(z: np.ndarray) -> np.ndarray:
    """E1(z) = (1 - exp(-z))/z (Re z >= 0): the series sum_j (-z)^j/(j+1)!
    by Horner where |z| < PLUME_SERIES_RADIUS, the plain form elsewhere."""
    z = np.asarray(z, dtype=complex)
    out = np.empty(z.shape, dtype=complex)
    small = np.abs(z) < PLUME_SERIES_RADIUS
    zs = z[small]
    c = [1.0/math.factorial(j+1) for j in range(_PLUME_SERIES_TERMS+1)]
    acc = np.full(zs.shape, c[-1], dtype=complex)
    for cj in reversed(c[:-1]):
        acc = acc*(-zs)+cj
    out[small] = acc
    zb = z[~small]
    out[~small] = (1.0-np.exp(-zb))/zb
    return out


@dataclasses.dataclass(frozen=True, eq=False)
class PlumeSource:
    """A salt-carried hot spot (V10 plume, P2b): a salt temperature
    fluctuation T_s(omega) (K; one real scalar process with one-sided per-Hz
    PSD psd, K^2/Hz, a nonnegative scalar or a callable of omega such as
    lorentzian_psd) imposed at x_s_cm in [0, core_length_cm), carried
    downstream at salt_speed_cm_s and exchanging heat with the graphite:

        T(x, omega) = T_s exp(-kappa (x - x_s)), x >= x_s (0 upstream),
        kappa = (i omega/u)(1 + a_f/(i omega + a_g)),
        Gamma(x, omega) = T(x, omega) a_g/(i omega + a_g)  (graphite),

    a_f = exchange_salt_per_s = hA/M_f and a_g = exchange_graphite_per_s =
    hA/M_g (1/s, >= 0; a_f = 0 the frozen pattern; a_f > 0 needs a_g > 0).
    Single pass: no return of the temperature through the loop. Build it
    with plume_source() (direct construction runs the same validation).
    Accepted by localized_csd and localized_records wherever a
    LocalizedSource is."""
    name: str
    psd: object
    x_s_cm: float
    salt_speed_cm_s: float
    core_length_cm: float
    exchange_salt_per_s: float = 0.0
    exchange_graphite_per_s: float = 0.0

    kind = 'plume'
    amplitude_unit = 'K'

    def __post_init__(self):
        name = self.name
        if not isinstance(name, str) or not name:
            raise ValueError(f'source name must be a nonempty string, got '
                             f'{name!r}')
        if isinstance(self.psd, (str, bytes)):
            raise ValueError(f'plume {name!r}: psd must be a nonnegative scalar '
                             '(white) or a callable of omega (lorentzian_psd, '
                             'band_psd or the caller\'s); unknown law '
                             f'{self.psd!r}')
        psd = _check_psd_arg(self.psd, f'plume {name!r} psd', none_ok=False)
        u, a_f, a_g, length, x_s = _plume_rates(
            self.salt_speed_cm_s, self.exchange_salt_per_s,
            self.exchange_graphite_per_s, self.core_length_cm, self.x_s_cm)
        for key, value in (('psd', psd), ('x_s_cm', x_s),
                           ('salt_speed_cm_s', u), ('core_length_cm', length),
                           ('exchange_salt_per_s', a_f),
                           ('exchange_graphite_per_s', a_g)):
            object.__setattr__(self, key, value)

    def psd_column(self, omega_rad_s) -> np.ndarray:
        """The temperature PSD S_T at the omega axis (rad/s, each > 0) as a
        (F,) finite nonnegative column (K^2/Hz; ValueError otherwise)."""
        omega = spectra.frequency_axes(omega_rad_s)[1]
        return _psd_column(self.psd, omega, f'plume {self.name!r} psd')

    def decay(self, omega_rad_s) -> np.ndarray:
        """kappa (F,) (1/cm) at the omega axis: plume_decay with this plume's
        speed and exchange rates."""
        return plume_decay(omega_rad_s, salt_speed_cm_s=self.salt_speed_cm_s,
                           exchange_salt_per_s=self.exchange_salt_per_s,
                           exchange_graphite_per_s=self.exchange_graphite_per_s)

    def graphite_factor(self, omega_rad_s) -> np.ndarray:
        """a_g/(i omega + a_g) (F,) at the omega axis (rad/s, each > 0): the
        graphite temperature per kelvin of local salt temperature (0 when
        a_g = 0: no exchange)."""
        omega = _omega_axis(omega_rad_s)
        return _graphite(omega, self.exchange_graphite_per_s)

    def describe(self) -> dict:
        """Every input with its grounding status: the transport law is
        grounded in msrnoise.feedback's salt and graphite rows; every
        number (temperature spectrum, x_s, speed, length, exchange rates)
        is a labeled assumption."""
        status = 'labeled assumption'
        return dict(
            name=self.name,
            kind=dict(value=self.kind,
                      note='V10, a salt-carried hot spot (a prescribed salt '
                           'temperature at x_s, not driven by the flux)'),
            amplitude_unit=dict(value=self.amplitude_unit,
                                note='kelvin of salt temperature at x_s'),
            transport_law=dict(status='grounded', law=_PLUME_TRANSPORT_LAW,
                               grounding='msrnoise.feedback thermal rows (D3), '
                                         'their continuum limit'),
            strength=dict(status=status, psd=_psd_describe(self.psd),
                          note='the temperature PSD level at x_s, K^2/Hz'),
            spectrum=dict(status=status, psd=_psd_describe(self.psd),
                          note='the spectral law of T_s'),
            position=dict(status=status, x_s_cm=self.x_s_cm),
            salt_speed_cm_s=dict(status=status, value=self.salt_speed_cm_s),
            core_length_cm=dict(status=status, value=self.core_length_cm),
            exchange_salt_per_s=dict(status=status,
                                     value=self.exchange_salt_per_s,
                                     note='a_f = hA/M_f'),
            exchange_graphite_per_s=dict(status=status,
                                         value=self.exchange_graphite_per_s,
                                         note='a_g = hA/M_g'),
            literature=dict(_LOCALIZED_LITERATURE),
            model=('T(x, omega) = T_s(omega) exp(-kappa (x - x_s)): one real '
                   'scalar strength process, coherent in space (rank 1); '
                   'single pass'))


def plume_source(name, *, psd, x_s_cm, salt_speed_cm_s, core_length_cm,
                 exchange_salt_per_s=0.0,
                 exchange_graphite_per_s=0.0) -> PlumeSource:
    """Build a PlumeSource (every argument but name keyword-only, every one
    validated; ValueError naming the input otherwise): psd a nonnegative
    finite scalar or a callable of omega (K^2/Hz); x_s_cm in [0,
    core_length_cm); salt_speed_cm_s and core_length_cm finite and > 0;
    exchange_salt_per_s (a_f) and exchange_graphite_per_s (a_g) finite and
    >= 0, a_f > 0 only with a_g > 0."""
    return PlumeSource(name=name, psd=psd, x_s_cm=x_s_cm,
                       salt_speed_cm_s=salt_speed_cm_s,
                       core_length_cm=core_length_cm,
                       exchange_salt_per_s=exchange_salt_per_s,
                       exchange_graphite_per_s=exchange_graphite_per_s)


def _omega_axis(omega_rad_s) -> np.ndarray:
    """A scalar or 1-D omega (rad/s, each finite and > 0) as (F,)."""
    a = _omega_values(omega_rad_s, 'omega_rad_s')
    return spectra.frequency_axes(np.atleast_1d(a))[1]


def plume_decay(omega_rad_s, *, salt_speed_cm_s, exchange_salt_per_s,
                exchange_graphite_per_s) -> np.ndarray:
    """The plume's complex decay rate kappa (F,) (1/cm) at omega (rad/s; a
    scalar or a 1-D array, each finite and > 0):

        kappa(omega) = (i omega/u)(1 + a_f/(i omega + a_g)),

    u = salt_speed_cm_s > 0, a_f = exchange_salt_per_s >= 0, a_g =
    exchange_graphite_per_s >= 0 (a_f > 0 needs a_g > 0). Re kappa =
    omega^2 a_f/(u (a_g^2 + omega^2)) >= 0: the pattern decays downstream."""
    u, a_f, a_g = _plume_rates(salt_speed_cm_s, exchange_salt_per_s,
                               exchange_graphite_per_s)
    return _decay(_omega_axis(omega_rad_s), u, a_f, a_g)


def plume_factor(edges_cm, omega, plume) -> np.ndarray:
    """The plume's cell factor w (n,) complex at one omega (rad/s, finite,
    > 0) on the cells of edges_cm ((n + 1,) finite, strictly increasing,
    the first 0 and the last the plume's core_length_cm, each within 1e-12
    of it): the exact cell average of exp(-kappa (x - x_s)) over the part
    [alpha_k, beta_k] of cell k at or beyond x_s (length l_k, cell width
    dx_k),

        w_k = (l_k/dx_k) exp(-kappa (alpha_k - x_s)) E1(kappa l_k),
        E1(z) = (1 - exp(-z))/z (series where |z| < PLUME_SERIES_RADIUS),

    exactly 0.0 in cells wholly upstream of x_s; phase referenced to x_s
    (|w_k| <= 1)."""
    if not isinstance(plume, PlumeSource):
        raise ValueError('plume must be a PlumeSource (plume_source()), got '
                         f'{type(plume).__name__}')
    w = _positive_real(omega, 'omega')
    e = np.asarray(edges_cm)
    if np.iscomplexobj(e) or e.dtype == bool or e.dtype == object:
        raise ValueError('edges_cm must be a real 1-D array of cell edges (cm)')
    try:
        e = np.array(e, dtype=float)
    except (TypeError, ValueError):
        raise ValueError('edges_cm must be a real 1-D array of cell edges '
                         '(cm)') from None
    if e.ndim != 1 or e.size < 2:
        raise ValueError(f'edges_cm must be a 1-D array of n + 1 >= 2 cell '
                         f'edges, got shape {e.shape}')
    if not np.all(np.isfinite(e)) or not np.all(np.diff(e) > 0):
        raise ValueError('edges_cm must be finite and strictly increasing')
    length = plume.core_length_cm
    tol = 1e-12*length
    if abs(e[0]) > tol or abs(e[-1]-length) > tol:
        raise ValueError(f'edges_cm must span the plume\'s core [0, '
                         f'{length!r}] cm within 1e-12 relative, got '
                         f'[{float(e[0])!r}, {float(e[-1])!r}]')
    kappa = _decay(np.array([w]), plume.salt_speed_cm_s,
                   plume.exchange_salt_per_s,
                   plume.exchange_graphite_per_s)[0]
    return _plume_cells(e[:-1], e[1:], plume.x_s_cm, kappa)


def _plume_cells(left: np.ndarray, right: np.ndarray, x_s: float,
                 kappa: complex) -> np.ndarray:
    """w_k of plume_factor on cells [left_k, right_k] at one kappa."""
    out = np.zeros(left.size, dtype=complex)
    down = right > x_s
    lo = np.maximum(left[down], x_s)
    hi = right[down]
    ln = hi-lo
    dx = hi-left[down]
    out[down] = (ln/dx)*np.exp(-kappa*(lo-x_s))*_plume_e1(kappa*ln)
    return out


def _term_units(terms, name: str) -> frozenset:
    units = set()
    for t in terms:
        unit = getattr(t, 'unit', None)
        if not isinstance(unit, str):
            raise ValueError(f'{name}: every term needs a unit (noise_sim.Term '
                             f'or noise_field.RemovalTerm), got '
                             f'{type(t).__name__}')
        units.add(unit)
    return frozenset(units)


def slab_plume_transfers(system, detectors, terms_salt, plume, omega_rad_s,
                         terms_graphite=None) -> dict:
    """The detector transfer of a salt-carried plume on a 1-D flowing slab at
    the omega axis (rad/s, each > 0), per kelvin of T_s:

        h(omega) = K_T,salt w + [a_g/(i omega + a_g)] K_T,graphite w,

    w = plume_factor on the mesh's cells, K_T,* = noise_field.element_kernel
    (system, detectors, terms_*, omega) (D, n); the second term only when
    terms_graphite is given (element terms per kelvin of graphite
    temperature, e.g. hot_spot_terms(...) with the graphite coefficient;
    their unit set must equal terms_salt's). The plume's speed and core
    length must match the system's salt speed and mesh length within 1e-12
    relative; a stagnant system is refused (ValueError naming the input).

    Returns h (F, D) complex, kappa (F,), graphite_factor (F,), plume_factor
    (F, n) (the w per omega), omega_rad_s, f_hz, below_verified_band and
    above_verified_band (spectra.band_flags), verified_band_rad_s,
    exact_route_checked (F,) all False with exact_route_note, thermal_note
    (PLUME_THERMAL_NOTE), graphite (bool) and the plume, terms, detectors and
    system descriptions. For fission terms (the delayed-neutron source riding
    the plume) the bound is `noise_sim.advected_omega_res`, above which
    `noise_field.field_csd` flags `propagating_unverified`; the thermal note
    names `feedback.thermal_omega_res`. noise_sim and noise_field are
    imported here only."""
    import msrnoise.noise_sim as _noise_sim
    _noise_sim.refuse_cell_system(system, 'void_noise.slab_plume_transfers')
    if not isinstance(plume, PlumeSource):
        raise ValueError('plume must be a PlumeSource (plume_source()), got '
                         f'{type(plume).__name__}')
    kind = getattr(system, 'kind', None)
    if kind != 'flowing':
        raise ValueError(f'slab_plume_transfers takes a flowing noise system '
                         f'(noise_sim.flowing_system), got kind {kind!r}')
    u_system = float(system.u)
    if abs(u_system-plume.salt_speed_cm_s) > 1e-12*abs(u_system):
        raise ValueError(f'the system\'s salt speed {u_system!r} cm/s must '
                         f'match the plume\'s salt_speed_cm_s '
                         f'{plume.salt_speed_cm_s!r} within 1e-12 relative')
    length = float(system.mesh.length)
    if abs(length-plume.core_length_cm) > 1e-12*length:
        raise ValueError(f'the system\'s mesh length {length!r} cm must match '
                         f'the plume\'s core_length_cm '
                         f'{plume.core_length_cm!r} within 1e-12 relative')
    omega = spectra.frequency_axes(omega_rad_s)[1]
    try:
        detectors = tuple(detectors)
        terms_salt = tuple(terms_salt)
        terms_graphite = (None if terms_graphite is None
                          else tuple(terms_graphite))
    except TypeError:
        raise ValueError('detectors, terms_salt and terms_graphite must be '
                         'sequences') from None
    if not terms_salt:
        raise ValueError('terms_salt must hold at least one element term')
    units_salt = _term_units(terms_salt, 'terms_salt')
    if terms_graphite is not None:
        if not terms_graphite:
            raise ValueError('terms_graphite must hold at least one element '
                             'term (or be None)')
        units_graphite = _term_units(terms_graphite, 'terms_graphite')
        if units_graphite != units_salt:
            raise ValueError(f'terms_graphite units {sorted(units_graphite)} '
                             f'differ from terms_salt units '
                             f'{sorted(units_salt)} (one amplitude unit per '
                             'kelvin for both)')
    import msrnoise.noise_sim as noise_sim
    import msrnoise.noise_field as noise_field
    left, right = noise_sim._cell_edges(system.mesh)
    kappa = _decay(omega, plume.salt_speed_cm_s, plume.exchange_salt_per_s,
                   plume.exchange_graphite_per_s)
    g_factor = _graphite(omega, plume.exchange_graphite_per_s)
    n = left.size
    h = np.empty((omega.size, len(detectors)), dtype=complex)
    w_all = np.empty((omega.size, n), dtype=complex)
    for i, w in enumerate(omega):
        wk = _plume_cells(left, right, plume.x_s_cm, kappa[i])
        w_all[i] = wk
        h[i] = noise_field.element_kernel(system, detectors, terms_salt,
                                          float(w)) @ wk
        if terms_graphite is not None:
            h[i] = h[i]+g_factor[i]*(noise_field.element_kernel(
                system, detectors, terms_graphite, float(w)) @ wk)
    flags = spectra.band_flags(omega, system.verified_band_rad_s)
    return dict(h=h, kappa=kappa, graphite_factor=g_factor, plume_factor=w_all,
                omega_rad_s=omega, f_hz=omega/spectra.TWO_PI,
                verified_band_rad_s=tuple(system.verified_band_rad_s), **flags,
                exact_route_checked=np.zeros(omega.size, dtype=bool),
                exact_route_note=_PLUME_EXACT_ROUTE_NOTE,
                thermal_note=PLUME_THERMAL_NOTE,
                graphite=terms_graphite is not None,
                plume=plume.describe(),
                terms_salt=[t.describe() for t in terms_salt],
                terms_graphite=(None if terms_graphite is None
                                else [t.describe() for t in terms_graphite]),
                detectors=[d.describe(system) for d in detectors],
                system=system.describe(),
                definition=('h(omega) = element_kernel(system, detectors, '
                            'terms_salt, omega) @ w + a_g/(i omega + a_g) '
                            'element_kernel(system, detectors, terms_graphite, '
                            'omega) @ w, w = plume_factor (exact cell averages '
                            'of exp(-kappa (x - x_s)))'))


# ---------------------------------------------------------------------------
# P2c: V9, a blockage as a flow change in one channel (fv2d x-z)
# ---------------------------------------------------------------------------

FLOW_REDISTRIBUTIONS = ('none', 'conserved')
"""What the other columns do when the channel's salt speed moves by delta_u
(P2c, V9-M1): 'none', nothing (the total volumetric flow changes);
'conserved', the rest R takes up the change as one common speed shift
-A_B/A_R delta_u (A_j = grid.column_areas()), so the total flow is held."""

_FLOW_METHODS = ('adjoint', 'forward')

_FLOW_EXACT_ROUTE_NOTE = ('no exact route covers a 2-D flow source; FL5 '
                          'compares the one-dimensional reduction with the '
                          'exact 1-D reference')

_FLOW_LITERATURE = dict(
    ssl=('docs/kb/sources/chvala-2024-msrr-ssl.md: 8 radial positions to '
         'identify a channel blockage (p. 5, sec. 3.4; line 181); flow '
         'blockage, local salt boiling behind a blocked channel (line 225)'),
    ssm09=('docs/kb/sources/pazsit-2009-ssm2009-38.md: several channels at '
           'different speeds, section 1.4 (lines 17, 38, 186-188)'),
    ane90=('docs/kb/sources/dykin-2016-ane90.md: a velocity perturbation '
           'enters only the precursor source, -du dC0/dx (line 49)'),
    williams=('docs/kb/sources/williams-1974-book.md: Seifritz, '
              'coolant-velocity noise (line 392)'),
    note=('no kb card gives a blockage speed, a speed-fluctuation spectrum, '
          'a channel width or a redistribution: every such number is a '
          'labeled assumption'))

_FLOW_TRANSPORT_LAW = (
    'the upwind precursor rows of the fv2d block are linear in the column '
    'speed u_j (fv2d.block_velocity_derivative: diagonal 1/dz_k, '
    'subdiagonal -1/dz_k, a channel inlet -h_j/dz_0, the mixed inlet\'s '
    'outlet weights w_j = u_j A_j/sum_k u_k A_k, whose change reaches the '
    'inlet one loop time later, h_c(omega)); the loop time is held and '
    'the loop transit unmodulated: where the total flow changes (\'none\'), '
    'the change of the loop transit of a loop of fixed volume is omitted; '
    'fission, the neutron rows and the transverse coupling do not depend '
    'on u')

_FLOW_MODEL = (
    'delta u_j(t) = c_j delta_u(t) in every column j, uniform along z (k = '
    '0: the whole channel changes at once; no carried speed pattern); one '
    'real scalar process delta_u (cm/s); c_j = 1 on the channel B; '
    '\'none\': 0 elsewhere; \'conserved\': -A_B/A_R on the rest R')

_FLOW_WEIGHT_TERM = (
    '(u_i/dz_0) [h_c(omega) - h_c(0)] sum_j dw_j C0_(c,j,out) on the inlet '
    'row of column i and family c, dw_j = (c_j A_j - w_j sum_l c_l A_l)/Q, '
    'w_j = u_j A_j/Q, Q = sum_k u_k A_k, h_c(omega) = '
    'transport.loop_transfer(omega, lambda_c, loop_time_s, '
    'return_fraction): the salt entering now carries h_c(0), the change of '
    'the outlet mixing weights reaches the inlet one loop time later and '
    'carries h_c(omega) in total')

_FLOW_LOOP_TIME_NOTE = (
    'the loop time is held; under \'none\' the total flow changes, and the '
    'change of the loop transit that a loop of fixed volume would then have '
    'is omitted (a channel inlet, one loop per column, holds its loop times '
    'under both redistributions)')

_FLOW_FORCING_DEFINITION = (
    'b = -sum_j c_j (dA/du_j)|_(omega = 0) x0 = -(D_B x0) + (A_B/A_R)(D_R '
    'x0) (the second term for \'conserved\' only), D_S = '
    'fv2d.block_velocity_derivative(sys2, 0.0, S), x0 = sys2.pack(phi0, '
    'c0); precursor rows only (the linearized product delta_u C of the '
    'upwind rows about the static state at its own speeds, the steady inlet '
    'C0_in = h(0) C0_out); a mixed inlet adds ' + _FLOW_WEIGHT_TERM +
    ', so b = b(omega) there; ' + _FLOW_LOOP_TIME_NOTE)

_FLOW_TRANSFER_DEFINITION = (
    'h_d(omega) = E_d(omega) N_d y_d(omega)^T b(omega), y_d = '
    'A(omega)^{-T} r_d (fv2d.importance, transpose, not conjugate transpose; method '
    '\'adjoint\') or r_d^T x, x = fv2d.solve(sys2, omega, source_c=<b\'s '
    'precursor part>)[\'x\'] (method \'forward\'); N_d = 1/y0_d for \'own\' '
    'detectors, else 1; E_d the electronics; per unit delta_u (cm/s); b '
    'depends on omega for a mixed inlet only (its weight term carries '
    'h_c(omega), all else h_c(0)); ' + _FLOW_LOOP_TIME_NOTE)


def _flow_columns(columns, name: str) -> tuple:
    """The channel's columns: a nonempty sequence of distinct nonnegative
    integers (bool and non-integer entries refused), returned sorted as a
    tuple of int."""
    if isinstance(columns, (str, bytes, dict)) or not hasattr(columns, '__iter__') \
            or (isinstance(columns, np.ndarray) and columns.ndim != 1):
        raise ValueError(f'flow source {name!r}: columns must be a nonempty '
                         'sequence of column indices (integers >= 0), got '
                         f'{columns!r}')
    try:
        items = list(columns)
    except TypeError:
        raise ValueError(f'flow source {name!r}: columns must be a nonempty '
                         'sequence of column indices (integers >= 0)') from None
    if not items:
        raise ValueError(f'flow source {name!r}: columns is empty (the channel '
                         'needs at least one column)')
    out = []
    for c in items:
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)):
            raise ValueError(f'flow source {name!r}: columns must be integers '
                             f'(not bool or float), got {c!r}')
        if c < 0:
            raise ValueError(f'flow source {name!r}: columns must be >= 0, got '
                             f'{int(c)}')
        out.append(int(c))
    dup = sorted({c for c in out if out.count(c) > 1})
    if dup:
        raise ValueError(f'flow source {name!r}: columns must be distinct; '
                         f'duplicated: {dup}')
    return tuple(sorted(out))


@dataclasses.dataclass(frozen=True, eq=False)
class FlowSource:
    """A blockage as a flow change in one channel (V9, P2c): one real scalar
    salt-speed fluctuation delta_u(t) (cm/s; one-sided per-Hz PSD psd in
    (cm/s)^2/Hz, a nonnegative scalar or a callable of omega such as
    lorentzian_psd) applied uniformly along z to every column of columns
    (the channel B, stored sorted), with the redistribution of
    FLOW_REDISTRIBUTIONS over the other columns. Build it with flow_source()
    (direct construction runs the same validation). Accepted by
    localized_csd and localized_records wherever a LocalizedSource is
    (record channel 'q:<name>', unit 'cm/s')."""
    name: str
    psd: object
    columns: tuple
    redistribution: str

    kind = 'flow'
    amplitude_unit = 'cm/s'

    def __post_init__(self):
        name = self.name
        if not isinstance(name, str) or not name:
            raise ValueError(f'source name must be a nonempty string, got '
                             f'{name!r}')
        if isinstance(self.psd, (str, bytes)):
            raise ValueError(f'flow source {name!r}: psd must be a nonnegative '
                             'scalar (white) or a callable of omega '
                             '(lorentzian_psd, band_psd or the caller\'s); '
                             f'unknown law {self.psd!r}')
        psd = _check_psd_arg(self.psd, f'flow source {name!r} psd',
                             none_ok=False)
        cols = _flow_columns(self.columns, name)
        red = self.redistribution
        if not isinstance(red, str) or red not in FLOW_REDISTRIBUTIONS:
            raise ValueError(f'flow source {name!r}: redistribution must be one '
                             f'of {FLOW_REDISTRIBUTIONS}, got {red!r}')
        object.__setattr__(self, 'psd', psd)
        object.__setattr__(self, 'columns', cols)

    def psd_column(self, omega_rad_s) -> np.ndarray:
        """The speed PSD S_u at the omega axis (rad/s, each > 0) as a (F,)
        finite nonnegative column ((cm/s)^2/Hz; ValueError otherwise, naming
        the source)."""
        omega = spectra.frequency_axes(omega_rad_s)[1]
        return _psd_column(self.psd, omega, f'flow source {self.name!r} psd')

    def describe(self) -> dict:
        """Every input with its grounding status: the transport law is
        grounded in the fv2d block; the strength, spectrum, channel and
        redistribution are labeled assumptions, with the literature
        pointers."""
        status = 'labeled assumption'
        red_note = ('c_j = 1 on the channel, 0 elsewhere (the total flow '
                    'changes; the loop time is held, so the change of the '
                    'loop transit of a loop of fixed volume is omitted)'
                    if self.redistribution == 'none' else
                    'c_j = 1 on the channel, -A_B/A_R on the rest (the total '
                    'volumetric flow held)')
        return dict(
            name=self.name,
            kind=dict(value=self.kind,
                      note='V9, a blockage as a flow change in one channel '
                           '(the salt speed of a set of columns fluctuates)'),
            amplitude_unit=dict(value=self.amplitude_unit,
                                note='the salt-speed fluctuation delta_u of '
                                     'every column of the channel'),
            transport_law=dict(status='grounded', law=_FLOW_TRANSPORT_LAW,
                               grounding='msrnoise.fv2d block '
                                         '(fv2d.block_velocity_derivative)'),
            strength=dict(status=status, psd=_psd_describe(self.psd),
                          note='the speed PSD level, (cm/s)^2/Hz'),
            spectrum=dict(status=status, psd=_psd_describe(self.psd),
                          note='the spectral law of delta_u'),
            channel=dict(status=status, columns=list(self.columns),
                         note='column indices of the x-z system (adjacency '
                              'not required); the static speeds of the '
                              'system, the blocked one included, are the '
                              'caller\'s'),
            redistribution=dict(status=status, value=self.redistribution,
                                note=red_note),
            literature=dict(_FLOW_LITERATURE),
            model=_FLOW_MODEL)


def flow_source(name, *, psd, columns, redistribution) -> FlowSource:
    """Build a FlowSource (every argument but name keyword-only, every one
    validated; ValueError naming the input otherwise): psd a nonnegative
    finite scalar (white) or a callable of omega ((cm/s)^2/Hz, the L1 laws);
    columns a nonempty sequence of distinct nonnegative integers (bool and
    non-integer refused; stored sorted; their range is checked on the
    system); redistribution in FLOW_REDISTRIBUTIONS, required (no
    default)."""
    return FlowSource(name=name, psd=psd, columns=columns,
                      redistribution=redistribution)


def _flow_system(sys2, what: str, *, state: bool):
    """msrnoise.fv2d, after checking that sys2 is an x-z fv2d System2D with
    a precursor family (and, with state=True, its critical state)."""
    import msrnoise.fv2d as fv2d
    if not isinstance(sys2, fv2d.System2D):
        raise ValueError(f'{what}: sys2 must be an fv2d System2D '
                         f'(fv2d.system_2d), got {type(sys2).__name__}')
    if sys2.grid.geometry != 'xz':
        raise ValueError(f"{what}: sys2 must be an x-z system (geometry 'xz'), "
                         f'got geometry {sys2.grid.geometry!r}; for an r-z '
                         'system (a ring or an azimuthally localized channel) '
                         'use rz_flow_weights, rz_flow_forcing or '
                         'rz_flow_transfers')
    if state:
        if sys2.phi0 is None or sys2.c0 is None:
            raise ValueError(f'{what}: sys2 has no critical state (phi0 is '
                             'None: a supplied nu_scale); the forcing '
                             'linearizes about phi0 and c0')
        if sys2.C == 0:
            raise ValueError(f'{what}: sys2 has no precursor family; the salt '
                             'speed enters only the precursor rows, so the '
                             'forcing would be zero')
    return fv2d


def _check_flow_source(source, what: str) -> FlowSource:
    if not isinstance(source, FlowSource):
        raise ValueError(f'{what}: source must be a FlowSource (flow_source()), '
                         f'got {type(source).__name__}')
    return source


def _flow_sets(sys2, source: FlowSource) -> dict:
    """B, R, the column areas and their sums over B and R on sys2 (columns
    in [0, n_x) required; 'conserved' with R empty refused)."""
    nx = sys2.nx
    out = [c for c in source.columns if c >= nx]
    if out:
        raise ValueError(f'flow source {source.name!r}: columns {out} lie '
                         f'outside [0, {nx}) (the system has {nx} columns)')
    B = np.array(source.columns, dtype=np.int64)
    in_b = np.zeros(nx, dtype=bool)
    in_b[B] = True
    R = np.flatnonzero(~in_b).astype(np.int64)
    if source.redistribution == 'conserved' and R.size == 0:
        raise ValueError(f"flow source {source.name!r}: redistribution "
                         "'conserved' needs at least one column outside the "
                         f'channel; columns {list(source.columns)} hold every '
                         f'one of the {nx} columns')
    A = np.array(sys2.grid.column_areas(), dtype=float)
    A_B = float(np.sum(A[B]))
    A_R = float(np.sum(A[R])) if R.size else 0.0
    return dict(B=B, R=R, areas=A, area_set=A_B, area_rest=A_R)


def channel_flow_weights(sys2, source) -> np.ndarray:
    """The speed change c_j (n_x,) of every column per unit delta_u (V9-M1):
    1.0 on the channel B; on the rest R 0.0 ('none') or -A_B/A_R
    ('conserved'), A_j = sys2.grid.column_areas() (x-z: dx_j), so that
    sum_j c_j A_j = 0 for 'conserved'. sys2 an x-z fv2d System2D (ValueError
    naming the input otherwise; no critical state needed here)."""
    _flow_system(sys2, 'channel_flow_weights', state=False)
    source = _check_flow_source(source, 'channel_flow_weights')
    sets = _flow_sets(sys2, source)
    c = np.zeros(sys2.nx)
    c[sets['B']] = 1.0
    if source.redistribution == 'conserved':
        c[sets['R']] = -(sets['area_set']/sets['area_rest'])
    return c


def _flow_omega(omega_rad_s, needed: bool, what: str):
    """omega_rad_s of a flow forcing as a float >= 0 (rad/s), or None when it
    is not given and not needed. needed: the forcing holds the weight term of
    a mixed inlet, which depends on omega (no silent default)."""
    if omega_rad_s is None:
        if needed:
            raise ValueError(f"{what}: omega_rad_s is required on a 'mixed' "
                             'inlet: the change of the outlet mixing weights '
                             'reaches the inlet one loop time later, so the '
                             'forcing depends on omega (h_c(omega))')
        return None
    return _nonnegative_real(omega_rad_s, f'{what}: omega_rad_s')


def _mixed_weight_rows(sys2, c):
    """None unless the inlet is 'mixed'; else (C, n_x) (u_i/dz_0) sum_j dw_j
    C0_(c,j,out), the change of a mixed inlet's flow-weighted outlet
    concentration per unit delta_u, before the loop: dw_j = (c_j A_j - w_j
    sum_l c_l A_l)/Q for column speed changes c (n_x,) (order 0), w =
    sys2.mixed_weights(), Q = sum_k u_k A_k, C0_out the last axial cell of
    sys2.c0. The loop's factor is not applied here."""
    if sys2.inlet != 'mixed':
        return None
    u = np.asarray(sys2.profile, dtype=float)
    A = np.asarray(sys2.grid.column_areas(), dtype=float)
    dq = np.asarray(c, dtype=float)*A
    dw = (dq-sys2.mixed_weights()*np.sum(dq))/np.sum(u*A)
    out = np.asarray(sys2.c0, dtype=float)[:, :, -1]
    dz0 = float(sys2.grid.z_mesh.cell_widths[0])
    return (out@dw)[:, None]*(u/dz0)


def _delayed_weight_forcing(sys2, b, weight_rows, omega: float) -> np.ndarray:
    """The order-0 forcing at omega from its omega = 0 part b (N,), which
    holds the weight term with h_c(0): b + [h_c(omega) - h_c(0)]
    weight_rows on the inlet rows (weight_rows of _mixed_weight_rows, h_c =
    transport.loop_transfer), because the outlet weights of one loop time ago
    set the inlet concentration now. b itself (unchanged, not copied) without
    weight rows and at omega = 0."""
    if weight_rows is None or omega == 0.0:
        return b
    import msrnoise.transport as transport
    out = np.array(b, dtype=complex)
    F, nz = sys2.G+sys2.C, sys2.nz
    for c, pre in enumerate(sys2.precursors):
        h, h0 = (complex(transport.loop_transfer(w, float(pre['lambda']),
                                                 float(sys2.loop_time_s),
                                                 sys2.return_fraction))
                 for w in (omega, 0.0))
        rows = np.arange(sys2.nx)*F*nz+(sys2.G+c)*nz
        out[rows] = out[rows]+(h-h0)*weight_rows[c]
    if not np.all(np.isfinite(out)):
        raise FloatingPointError(f'non-finite flow forcing at omega = {omega}')
    return out


def _channel_static_forcing(fv2d, sys2, source) -> tuple:
    """(b, sets, weights, coefficient) of a channel flow source: b (N,)
    complex the forcing with every term at omega = 0, sets of _flow_sets,
    weights (n_x,) c_j, coefficient A_B/A_R (None for 'none')."""
    sets = _flow_sets(sys2, source)
    x0 = sys2.pack(sys2.phi0, sys2.c0)
    b = -(fv2d.block_velocity_derivative(sys2, 0.0, sets['B'])@x0)
    coef = None
    if source.redistribution == 'conserved':
        coef = sets['area_set']/sets['area_rest']
        b = b+coef*(fv2d.block_velocity_derivative(sys2, 0.0, sets['R'])@x0)
    b = np.asarray(b, dtype=complex)
    if not np.all(np.isfinite(b)):
        raise FloatingPointError('non-finite channel flow forcing')
    if np.any(sys2.unpack(b)[0] != 0.0):
        raise RuntimeError('channel flow forcing has a nonzero neutron row (the '
                           'velocity derivative acts on the precursor rows only)')
    weights = np.zeros(sys2.nx)
    weights[sets['B']] = 1.0
    if coef is not None:
        weights[sets['R']] = -coef
    return b, sets, weights, coef


def _channel_forcing_summary(source, sets: dict, weights, coef,
                             max_abs_b: float) -> dict:
    return dict(weights=weights, columns=tuple(int(c) for c in sets['B']),
                rest_columns=tuple(int(c) for c in sets['R']),
                areas=sets['areas'], area_set=sets['area_set'],
                area_rest=sets['area_rest'], conserved_coefficient=coef,
                redistribution=source.redistribution, max_abs_b=max_abs_b,
                definition=_FLOW_FORCING_DEFINITION)


def channel_flow_forcing(sys2, source, omega_rad_s=None) -> dict:
    """The forcing of a channel flow source per unit delta_u (V9-M2):

        b = -(D_B x0) + (A_B/A_R)(D_R x0)   (second term 'conserved' only),

    D_S = fv2d.block_velocity_derivative(sys2, 0.0, S) (the exact sum of
    dA/du_j over S at omega = 0), x0 = sys2.pack(sys2.phi0, sys2.c0). A mixed
    inlet adds

        (u_i/dz_0) [h_c(omega) - h_c(0)] sum_j dw_j C0_(c,j,out)

    to the inlet row of column i and family c, dw_j = (c_j A_j - w_j sum_l
    c_l A_l)/Q, w_j = u_j A_j/Q, Q = sum_k u_k A_k, h_c(omega) =
    transport.loop_transfer(omega, lambda_c, loop_time_s, return_fraction):
    the salt that enters now carries the static inlet concentration, so
    h_c(0); the change of the outlet mixing weights reaches the inlet one
    loop time later, so h_c(omega) in total. The loop time is held: under
    'none' the total flow changes, and the change of the loop transit that a
    loop of fixed volume would then have is omitted.

    sys2 an x-z fv2d System2D with its critical state and a precursor family.
    omega_rad_s: a finite real scalar >= 0 (rad/s; bool refused). Required
    for a mixed inlet, no default; for an open or a channel inlet optional,
    without effect on b. ValueError naming the input otherwise.

    Returns b (N,) complex, source_c (C, n_x, n_z) complex (b's precursor
    part, for fv2d.solve), omega_rad_s (None if not given), weights (n_x,)
    (channel_flow_weights), columns (B), rest_columns (R), areas (n_x,),
    area_set A_B, area_rest A_R, conserved_coefficient (A_B/A_R, or None for
    'none'), redistribution, max_abs_b and definition. fv2d is imported here
    only."""
    what = 'channel_flow_forcing'
    fv2d = _flow_system(sys2, what, state=True)
    source = _check_flow_source(source, what)
    b, sets, weights, coef = _channel_static_forcing(fv2d, sys2, source)
    w = _flow_omega(omega_rad_s, sys2.inlet == 'mixed', what)
    b = _delayed_weight_forcing(sys2, b, _mixed_weight_rows(sys2, weights), w)
    return dict(b=b, source_c=sys2.unpack(b)[1], omega_rad_s=w,
                **_channel_forcing_summary(source, sets, weights, coef,
                                           float(np.abs(b).max())))


def channel_flow_transfers(sys2, detectors, source, omega_rad_s, *,
                           method: str = 'adjoint') -> dict:
    """The detector transfer of a channel flow source per unit delta_u (cm/s)
    at the omega axis (rad/s, a nonempty 1-D array, each finite and > 0)
    (V9-M3):

        h_d(omega) = E_d(omega) N_d y_d(omega)^T b(omega),
        y_d = A(omega)^{-T} r_d,

    b(omega) = channel_flow_forcing(sys2, source, omega)['b'] at each omega
    of the axis (it depends on omega for a mixed inlet only: h_c(omega) on
    the change of the outlet mixing weights, h_c(0) on all else; the loop
    time held, the loop-transit change of a loop of fixed volume omitted
    under 'none'), y_d by fv2d.importance
    (method 'adjoint', default) or h_d = E_d N_d r_d^T x with x =
    fv2d.solve(sys2, omega, source_c=<b's precursor part>)['x'] (method
    'forward'); r_d = fv2d.detector_rows, N_d = 1/y0_d for 'own' detectors
    (y0 = r_d^T x0), else 1; E_d = d.electronics_factor(omega). sys2 an x-z
    fv2d System2D with its critical state; detectors modal.InCoreDetector or
    modal.PatchDetector (x-z).

    Returns h (F, D) complex, y0 (D,), backward_error (adjoint (F, D)
    against A^T; forward (F,)) with backward_error_axes, omega_rad_s, f_hz,
    verified_band_rad_s, below_verified_band and above_verified_band
    (spectra.band_flags), advected_above_omega_res (F,) (omega above
    fv2d.advected_omega_res, every omega when that bound is None; reported,
    not refused) with advected_omega_res (the record), exact_route_checked
    (F,) all False with exact_route_note, forcing (the summary of
    channel_flow_forcing without b, source_c and omega_rad_s; max_abs_b the
    maximum over the omega axis), the source, detector and
    system descriptions, method, units and definition. fv2d and modal are
    imported here only."""
    fv2d = _flow_system(sys2, 'channel_flow_transfers', state=True)
    source = _check_flow_source(source, 'channel_flow_transfers')
    if not isinstance(method, str) or method not in _FLOW_METHODS:
        raise ValueError(f'method must be one of {_FLOW_METHODS}, got '
                         f'{method!r}')
    import msrnoise.modal as modal
    detectors = modal._check_detectors(detectors)
    f, omega = spectra.frequency_axes(omega_rad_s)
    b0, sets, weights, coef = _channel_static_forcing(fv2d, sys2, source)
    weight_rows = _mixed_weight_rows(sys2, weights)
    max_b = 0.0
    rows = fv2d.detector_rows(sys2, detectors)
    y0 = rows@sys2.pack(sys2.phi0, sys2.c0)
    own = np.array([d.normalization == 'own' for d in detectors])
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is not '
                             "positive ('own' normalization)")
    nd = len(detectors)
    h = np.empty((omega.size, nd), dtype=complex)
    be = np.empty((omega.size, nd)) if method == 'adjoint' else \
        np.empty(omega.size)
    for i, w in enumerate(omega):
        w = float(w)
        b = _delayed_weight_forcing(sys2, b0, weight_rows, w)
        max_b = max(max_b, float(np.abs(b).max()))
        if method == 'adjoint':
            imp = fv2d.importance(sys2, detectors, w)
            raw = imp['importance']@b
            be[i] = imp['backward_error']
        else:
            sol = fv2d.solve(sys2, w, source_c=sys2.unpack(b)[1])
            raw = rows@sol['x']
            be[i] = sol['backward_error']
        raw = np.array(raw, dtype=complex)
        for j, d in enumerate(detectors):
            if own[j]:
                raw[j] = raw[j]/y0[j]
            if d.electronics is not None:
                raw[j] = raw[j]*complex(d.electronics_factor(w))
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(be[i])):
            raise FloatingPointError(f'non-finite channel flow transfer at '
                                     f'omega = {w}')
        h[i] = raw
    res = fv2d.advected_omega_res(sys2)
    bound = res['omega_res_rad_s']
    above = (np.ones(omega.size, dtype=bool) if bound is None
             else omega > bound)
    flags = spectra.band_flags(omega, sys2.verified_band_rad_s)
    summary = _channel_forcing_summary(source, sets, weights, coef, max_b)
    units = [f'({d.unit()}) per cm/s of delta_u' for d in detectors]
    return dict(h=h, y0=y0, backward_error=be,
                backward_error_axes=(('f', 'detector') if method == 'adjoint'
                                     else ('f',)),
                omega_rad_s=omega, f_hz=f,
                verified_band_rad_s=tuple(sys2.verified_band_rad_s), **flags,
                advected_above_omega_res=above, advected_omega_res=res,
                exact_route_checked=np.zeros(omega.size, dtype=bool),
                exact_route_note=_FLOW_EXACT_ROUTE_NOTE,
                forcing=summary, source=source.describe(),
                detectors=[d.describe() for d in detectors],
                system=sys2.describe(), method=method, units=units,
                definition=_FLOW_TRANSFER_DEFINITION)


# ---------------------------------------------------------------------------
# P2d: V9 on the cylinder, a ring and an azimuthally localized channel (r-z)
# ---------------------------------------------------------------------------

_RZ_FLOW_EXACT_ROUTE_NOTE = ('no exact route covers a 2-D flow source; CF4 '
                             'compares the one-dimensional reduction with the '
                             'landed x-z route')

_RZ_FLOW_MODEL = (
    'delta u(r, theta, t) = delta_u(t) times a fixed speed pattern, uniform '
    'along z (k = 0; no carried speed pattern); one real scalar process '
    'delta_u (cm/s); a ring (FlowSource on radial columns): c_j as V9-M1, '
    'azimuthally uniform, order 0 only; an azimuthally localized channel '
    '(DiskFlowSource): the indicator 1_S of a modal.disk_channel section S, '
    'projected on the radial columns by azimuthal order (fv2d.rz_source_'
    'weights); \'conserved\': the rest of the cross-section takes the common '
    'shift -A_S/A_R; the static state is the system\'s own (axisymmetric): '
    'a static localized blockage is not representable')

_RZ_FLOW_WEIGHTS_DEFINITION = (
    'ring: c_j in row 0 of cos (1 on the ring B; \'none\' 0 elsewhere; '
    '\'conserved\' -A_B/A_R on the rest), every other row and sin zero; '
    'channel: w_c,m,i, w_s,m,i = fv2d.rz_source_weights(sys2, shape, '
    'm_max)[\'cos\'], [\'sin\'] (\'none\'); \'conserved\': w_c,0 - (A_S/A_R)'
    '(1 - w_c,0) at order 0 and (1 + A_S/A_R) w_m at m >= 1, A_S = sum_i '
    'w_c,0,i A_i, A_R = sum_i A_i - A_S (A_i = grid.column_areas(), the '
    'annuli); \'conserved\' with A_R <= 0 refused')

_RZ_FLOW_FORCING_DEFINITION = (
    'b_c,m = -sum_i w_c,m,i D_i^(m) x0 and b_s,m = -sum_i w_s,m,i D_i^(m) x0, '
    'D_i^(m) = fv2d.block_velocity_derivative(sys2, 0.0, [i], order=m), x0 = '
    'sys2.pack(phi0, c0) (a ring at order 0: -(D_B x0) + (A_B/A_R)(D_R x0), '
    'the second term for \'conserved\' only, D_S the set derivative); a mixed '
    'inlet\'s weight term enters at order 0 only, its static inflow at every '
    'order (at m >= 1, where D_i^(m) is the open inlet\'s, + w_m,i C0_in,c/dz_0 '
    'on the inlet row of column i and family c, C0_in,c = h_c(0) sum_j W_j '
    'C0_(c,j,out), W = sys2.mixed_weights()), a channel inlet\'s loop '
    'term at every order; precursor rows only (the linearized upwind product '
    'delta_u C about the static state); a mixed inlet adds at order 0, with '
    'c = w_c,0, ' + _FLOW_WEIGHT_TERM + ', so b_c,0 = b_c,0(omega) there; ' +
    _FLOW_LOOP_TIME_NOTE)

_RZ_FLOW_TRANSFER_DEFINITION = (
    'h_d(omega) = E_d(omega) N_d sum_(m=0)^(m_max) [c_d,m y_d,m^T b_c,m + '
    's_d,m y_d,m^T b_s,m], y_d,m = A_m(omega)^{-T} r_d,m (splu(sys2.block('
    'omega, order=m), permc_spec=fv2d.PERMC_SPEC).solve(r, trans=\'T\'): '
    'transpose, not conjugate transpose; method \'adjoint\') or r_d,m^T x with '
    'x = fv2d.solve(sys2, omega, source_c=<b\'s precursor part>, order=m)'
    '[\'x\'] per cos and sin (method \'forward\'); r_d,m, c_d,m, s_d,m and y0 '
    '(order 0) from fv2d.rz_detector_rows(sys2, detectors, m, m_max=m_max); '
    'N_d = 1/y0_d for \'own\' detectors, else 1; E_d the electronics; orders '
    'whose weights are all zero are not solved; per unit delta_u (cm/s); '
    'b_c,0 depends on omega for a mixed inlet only (its weight term carries '
    'h_c(omega), all else h_c(0)); ' + _FLOW_LOOP_TIME_NOTE)


@dataclasses.dataclass(frozen=True, eq=False)
class DiskFlowSource:
    """An azimuthally localized flow change on the cylinder (V9 in r-z, P2d):
    one real scalar salt-speed fluctuation delta_u(t) (cm/s; one-sided
    per-Hz PSD psd in (cm/s)^2/Hz, a nonnegative scalar or a callable of
    omega such as lorentzian_psd) applied uniformly along z inside a disk
    channel section (shape, a modal.DiskShape of kind 'channel', e.g.
    modal.disk_channel; checked against the disk when used), with the
    redistribution of FLOW_REDISTRIBUTIONS over the rest of the
    cross-section. Build it with disk_flow_source() (direct construction
    runs the same validation). Accepted by localized_csd and
    localized_records wherever a LocalizedSource is (record channel
    'q:<name>', unit 'cm/s')."""
    name: str
    psd: object
    shape: object
    redistribution: str

    kind = 'disk_flow'
    amplitude_unit = 'cm/s'

    def __post_init__(self):
        name = self.name
        if not isinstance(name, str) or not name:
            raise ValueError(f'source name must be a nonempty string, got '
                             f'{name!r}')
        if isinstance(self.psd, (str, bytes)):
            raise ValueError(f'disk flow source {name!r}: psd must be a '
                             'nonnegative scalar (white) or a callable of omega '
                             '(lorentzian_psd, band_psd or the caller\'s); '
                             f'unknown law {self.psd!r}')
        psd = _check_psd_arg(self.psd, f'disk flow source {name!r} psd',
                             none_ok=False)
        import msrnoise.modal as modal
        shape = self.shape
        if not isinstance(shape, modal.DiskShape):
            raise ValueError(f'disk flow source {name!r}: shape must be a '
                             "modal.DiskShape of kind 'channel' "
                             f'(modal.disk_channel), got {type(shape).__name__}')
        if shape.kind != 'channel':
            raise ValueError(f'disk flow source {name!r}: shape must be a disk '
                             f"channel section (kind 'channel'), got kind "
                             f'{shape.kind!r} (a point carries no flow area)')
        red = self.redistribution
        if not isinstance(red, str) or red not in FLOW_REDISTRIBUTIONS:
            raise ValueError(f'disk flow source {name!r}: redistribution must '
                             f'be one of {FLOW_REDISTRIBUTIONS}, got {red!r}')
        object.__setattr__(self, 'psd', psd)

    def psd_column(self, omega_rad_s) -> np.ndarray:
        """The speed PSD S_u at the omega axis (rad/s, each > 0) as a (F,)
        finite nonnegative column ((cm/s)^2/Hz; ValueError otherwise, naming
        the source)."""
        omega = spectra.frequency_axes(omega_rad_s)[1]
        return _psd_column(self.psd, omega, f'disk flow source {self.name!r} psd')

    def describe(self) -> dict:
        """Every input with its grounding status: the transport law is
        grounded in the fv2d r-z block; the strength, spectrum, channel
        section and redistribution are labeled assumptions, with the
        literature pointers."""
        status = 'labeled assumption'
        red_note = ('the speed changes by delta_u inside the section, 0 '
                    'elsewhere (the total flow changes; the loop time is '
                    'held, so the change of the loop transit of a loop of '
                    'fixed volume is omitted)'
                    if self.redistribution == 'none' else
                    'the speed changes by delta_u inside the section and by '
                    '-(A_S/A_R) delta_u on the rest of the cross-section (the '
                    'total volumetric flow held)')
        return dict(
            name=self.name,
            kind=dict(value=self.kind,
                      note='V9 on the cylinder (P2d), a blockage as a flow '
                           'change in an azimuthally localized channel (the '
                           'salt speed inside a disk section fluctuates)'),
            amplitude_unit=dict(value=self.amplitude_unit,
                                note='the salt-speed fluctuation delta_u '
                                     'inside the channel section'),
            transport_law=dict(status='grounded', law=_FLOW_TRANSPORT_LAW,
                               grounding='msrnoise.fv2d r-z block by azimuthal '
                                         'orders (fv2d.block_velocity_'
                                         'derivative(order=m), '
                                         'fv2d.rz_source_weights)'),
            strength=dict(status=status, psd=_psd_describe(self.psd),
                          note='the speed PSD level, (cm/s)^2/Hz'),
            spectrum=dict(status=status, psd=_psd_describe(self.psd),
                          note='the spectral law of delta_u'),
            channel=dict(status=status, shape=self.shape.describe(),
                         note='a disk section of radius radius_cm about '
                              '(r_cm, theta_deg), inside the disk; the static '
                              'speeds of the system (axisymmetric) are the '
                              'caller\'s'),
            redistribution=dict(status=status, value=self.redistribution,
                                note=red_note),
            literature=dict(_FLOW_LITERATURE),
            model=_RZ_FLOW_MODEL)


def disk_flow_source(name, *, psd, shape, redistribution) -> DiskFlowSource:
    """Build a DiskFlowSource (every argument but name keyword-only, every
    one validated; ValueError naming the input otherwise): psd a nonnegative
    finite scalar (white) or a callable of omega ((cm/s)^2/Hz, the L1 laws);
    shape a modal.DiskShape of kind 'channel' (modal.disk_channel; a point
    refused; its extent is checked against the disk of the system);
    redistribution in FLOW_REDISTRIBUTIONS, required (no default)."""
    return DiskFlowSource(name=name, psd=psd, shape=shape,
                          redistribution=redistribution)


def _rz_flow_system(sys2, what: str, *, state: bool):
    """msrnoise.fv2d, after checking that sys2 is an r-z fv2d System2D with
    a precursor family (and, with state=True, its critical state)."""
    import msrnoise.fv2d as fv2d
    if not isinstance(sys2, fv2d.System2D):
        raise ValueError(f'{what}: sys2 must be an fv2d System2D '
                         f'(fv2d.system_2d), got {type(sys2).__name__}')
    if sys2.grid.geometry != 'rz':
        raise ValueError(f"{what}: sys2 must be an r-z system (geometry 'rz', "
                         f'fv2d.grid_rz), got geometry {sys2.grid.geometry!r}; '
                         'for an x-z system use channel_flow_weights, '
                         'channel_flow_forcing or channel_flow_transfers')
    if state:
        if sys2.phi0 is None or sys2.c0 is None:
            raise ValueError(f'{what}: sys2 has no critical state (phi0 is '
                             'None: a supplied nu_scale); the forcing '
                             'linearizes about phi0 and c0')
        if sys2.C == 0:
            raise ValueError(f'{what}: sys2 has no precursor family; the salt '
                             'speed enters only the precursor rows, so the '
                             'forcing would be zero')
    return fv2d


def _check_rz_flow_source(source, what: str):
    if not isinstance(source, (FlowSource, DiskFlowSource)):
        raise ValueError(f'{what}: source must be a FlowSource (flow_source(), '
                         'a ring of radial columns) or a DiskFlowSource '
                         '(disk_flow_source(), a channel section), got '
                         f'{type(source).__name__}')
    return source


def _nonnegative_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or \
            not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer, got '
                         f'{value!r}')
    return int(value)


def _rz_order(order, m_max: int) -> int:
    m = _nonnegative_int(order, 'order')
    if m > m_max:
        raise ValueError(f'order must lie in [0, m_max = {m_max}], got {m}')
    return m


def _rz_checkpoints(checkpoints, m_max: int) -> list:
    """The checkpoint orders M (sorted, distinct), each an integer in [0,
    m_max]; None gives none."""
    if checkpoints is None:
        return []
    if isinstance(checkpoints, (str, bytes, dict)) or \
            not hasattr(checkpoints, '__iter__'):
        raise ValueError('checkpoints must be None or a sequence of orders '
                         f'(integers in [0, m_max = {m_max}]), got '
                         f'{checkpoints!r}')
    out = []
    for c in checkpoints:
        c = _nonnegative_int(c, 'checkpoints entry')
        if c > m_max:
            raise ValueError(f'checkpoints must lie in [0, m_max = {m_max}], '
                             f'got {c}')
        out.append(c)
    return sorted(set(out))


def _rz_weights(fv2d, sys2, source, m_max: int) -> dict:
    """The order weights (cos, sin (m_max + 1, n_r)) of a ring or a channel
    section on sys2, with the areas (V9c-M1)."""
    nx = sys2.nx
    cos = np.zeros((m_max+1, nx))
    sin = np.zeros((m_max+1, nx))
    conserved = source.redistribution == 'conserved'
    if isinstance(source, FlowSource):
        sets = _flow_sets(sys2, source)
        c = np.zeros(nx)
        c[sets['B']] = 1.0
        coef = None
        if conserved:
            coef = sets['area_set']/sets['area_rest']
            c[sets['R']] = -coef
        cos[0] = c
        return dict(form='ring', cos=cos, sin=sin, areas=sets['areas'],
                    area_set=sets['area_set'], area_rest=sets['area_rest'],
                    conserved_coefficient=coef,
                    columns=tuple(int(j) for j in sets['B']),
                    rest_columns=tuple(int(j) for j in sets['R']),
                    source_weights=None)
    shape = source.shape
    try:
        shape.check(sys2.grid.radius_cm)
    except ValueError as exc:
        raise ValueError(f'disk flow source {source.name!r}: {exc}') from None
    sw = fv2d.rz_source_weights(sys2, shape, m_max)
    wc = np.array(sw['cos'], dtype=float)
    ws = np.array(sw['sin'], dtype=float)
    A = np.array(sys2.grid.column_areas(), dtype=float)
    A_S = float(np.sum(wc[0]*A))
    A_R = float(np.sum(A))-A_S
    coef = None
    if conserved:
        if not A_R > 0:
            raise ValueError(f'disk flow source {source.name!r}: redistribution '
                             f"'conserved' needs a rest area A_R > 0; the "
                             f'section holds A_S = {A_S!r} of the cross-section '
                             f'{float(np.sum(A))!r} cm^2 (A_R = {A_R!r})')
        coef = A_S/A_R
        cos[0] = wc[0]-coef*(1.0-wc[0])
        cos[1:] = (1.0+coef)*wc[1:]
        sin[1:] = (1.0+coef)*ws[1:]
    else:
        cos[:] = wc
        sin[:] = ws
    return dict(form='channel', cos=cos, sin=sin, areas=A, area_set=A_S,
                area_rest=A_R, conserved_coefficient=coef, columns=None,
                rest_columns=None,
                source_weights=dict(nodes=sw['nodes'],
                                    rel_change=sw['rel_change'],
                                    method=sw['method']))


def _rz_solved(wts: dict, m: int) -> bool:
    return bool(np.any(wts['cos'][m] != 0.0) or np.any(wts['sin'][m] != 0.0))


def _rz_mixed_inflow(sys2) -> np.ndarray:
    """(C,) complex static inlet concentration of a mixed inlet, C0_in,c =
    h_c(0) sum_j W_j C0_(c,j,out): h_c(0) = transport.loop_transfer(0.0,
    lambda_c, loop_time_s, return_fraction) (as fv2d's block), W =
    sys2.mixed_weights(), C0_out the last axial cell of sys2.c0."""
    import msrnoise.transport as transport
    W = np.asarray(sys2.mixed_weights(), dtype=float)
    out = np.asarray(sys2.c0, dtype=float)[:, :, -1]
    cin = np.zeros(sys2.C, dtype=complex)
    for c, pre in enumerate(sys2.precursors):
        h = complex(transport.loop_transfer(0.0, float(pre['lambda']),
                                            float(sys2.loop_time_s),
                                            sys2.return_fraction))
        cin[c] = h*float(np.sum(W*out[c]))
    return cin


def _rz_order_forcing(fv2d, sys2, source, wts: dict, m: int,
                      x0: np.ndarray) -> tuple:
    """(b_cos, b_sin) (N,) complex of order m with every term at omega = 0
    (V9c-M2, amended 2026-11-20); zeros when the order's weights are all
    zero. A mixed inlet at m >= 1 adds the static inflow w_m,i C0_in,c/dz_0
    on the inlet row of each column and family (_rz_mixed_inflow): salt
    entering now, h_c(0) at every omega. At order 0 the weight term of a
    mixed inlet is here with h_c(0); _delayed_weight_forcing turns that into
    h_c(omega). The loop time is held: under 'none' the loop-transit change
    of a loop of fixed volume is omitted."""
    N = sys2.n_unknowns
    bc = np.zeros(N, dtype=complex)
    bs = np.zeros(N, dtype=complex)
    if not _rz_solved(wts, m):
        return bc, bs
    if wts['form'] == 'ring':
        cols = np.array(wts['columns'], dtype=np.int64)
        bc = -(fv2d.block_velocity_derivative(sys2, 0.0, cols, order=0)@x0)
        coef = wts['conserved_coefficient']
        if coef is not None:
            rest = np.array(wts['rest_columns'], dtype=np.int64)
            bc = bc+coef*(fv2d.block_velocity_derivative(sys2, 0.0, rest,
                                                         order=0)@x0)
        bc = np.asarray(bc, dtype=complex)
    else:
        wc, ws = wts['cos'][m], wts['sin'][m]
        for i in range(sys2.nx):
            a, s = float(wc[i]), float(ws[i])
            if a == 0.0 and s == 0.0:
                continue
            v = fv2d.block_velocity_derivative(sys2, 0.0, [i], order=m)@x0
            if a != 0.0:
                bc = bc-a*v
            if s != 0.0:
                bs = bs-s*v
        if sys2.inlet == 'mixed' and m >= 1:
            # The order-m block of a mixed inlet is the open inlet's, so its
            # derivative drops the inflow; the static inflow delta_u_m C0_in
            # is order m (the plenum's perturbation is order 0 only).
            cin = _rz_mixed_inflow(sys2)
            dz0 = float(sys2.grid.z_mesh.cell_widths[0])
            F, nz = sys2.G+sys2.C, sys2.nz
            for c in range(sys2.C):
                rows = np.arange(sys2.nx)*F*nz+(sys2.G+c)*nz
                bc[rows] = bc[rows]+wc*cin[c]/dz0
                bs[rows] = bs[rows]+ws*cin[c]/dz0
    for b in (bc, bs):
        if not np.all(np.isfinite(b)):
            raise FloatingPointError(f'non-finite r-z flow forcing at order {m}')
        if np.any(sys2.unpack(b)[0] != 0.0):
            raise RuntimeError('r-z flow forcing has a nonzero neutron row (the '
                               'velocity derivative acts on the precursor rows '
                               'only)')
    return bc, bs


def rz_flow_weights(sys2, source, *, m_max) -> dict:
    """The order weights of a flow source on an r-z fv2d system per unit
    delta_u (V9c-M1): cos and sin (m_max + 1, n_r). A ring (FlowSource on
    radial columns): c_j of V9-M1 in row 0 of cos (1.0 on the ring B; on the
    rest 0.0 ('none') or -A_B/A_R ('conserved')), zeros elsewhere. A channel
    section (DiskFlowSource): the order projections w_c,m,i, w_s,m,i of its
    indicator by fv2d.rz_source_weights(sys2, shape, m_max) ('none');
    'conserved': w_c,0 - (A_S/A_R)(1 - w_c,0) at order 0 and (1 + A_S/A_R)
    w_m at m >= 1, A_S = sum_i w_c,0,i A_i, A_R = sum_i A_i - A_S. A_j =
    sys2.grid.column_areas() (the annuli). No critical state needed here.

    Returns form ('ring' or 'channel'), cos, sin, areas (n_r,), area_set (A_B
    or A_S), area_rest (A_R), conserved_coefficient (area_set/area_rest, or
    None for 'none'), columns and rest_columns (a ring; None for a channel),
    source_weights (nodes, rel_change, method of the section quadrature;
    None for a ring), orders_nonzero, redistribution, m_max and definition.
    ValueError naming the input: not an r-z System2D, not a FlowSource or
    DiskFlowSource, m_max not a nonnegative integer, ring columns outside [0,
    n_r), a section outside the disk, 'conserved' with A_R <= 0."""
    fv2d = _rz_flow_system(sys2, 'rz_flow_weights', state=False)
    source = _check_rz_flow_source(source, 'rz_flow_weights')
    m_max = _nonnegative_int(m_max, 'm_max')
    wts = _rz_weights(fv2d, sys2, source, m_max)
    return dict(wts, redistribution=source.redistribution, m_max=m_max,
                orders_nonzero=[m for m in range(m_max+1)
                                if _rz_solved(wts, m)],
                definition=_RZ_FLOW_WEIGHTS_DEFINITION)


def rz_flow_forcing(sys2, source, order, *, m_max, omega_rad_s=None) -> dict:
    """The order-m forcing of a flow source on an r-z fv2d system per unit
    delta_u (V9c-M2):

        b_c,m = -sum_i w_c,m,i D_i^(m) x0,  b_s,m = -sum_i w_s,m,i D_i^(m) x0,

    w the rz_flow_weights at m_max, D_i^(m) =
    fv2d.block_velocity_derivative(sys2, 0.0, [i], order=m), x0 =
    sys2.pack(sys2.phi0, sys2.c0); a ring at order 0 in P2c's set form
    -(D_B x0) + (A_B/A_R)(D_R x0) ('conserved' second term), zeros at m >=
    1. A mixed inlet keeps its static inflow at every order (V9c-M2 as
    amended 2026-11-20): D_i^(m) at m >= 1 is the open inlet's, so b gains
    + w_m,i C0_in,c/dz_0 on the inlet row of column i and family c, C0_in,c
    = h_c(0) sum_j W_j C0_(c,j,out) (h_c(0) =
    transport.loop_transfer(0.0, lambda_c, loop_time_s, return_fraction), W
    = sys2.mixed_weights()): salt entering now, h_c(0) at every omega. Its
    mixing-weight term stays order 0 only (the outlet averages are
    azimuthal) and reaches the inlet one loop time later, so it carries
    h_c(omega): with c = w_c,0, b_c,0 gains

        (u_i/dz_0) [h_c(omega) - h_c(0)] sum_j dw_j C0_(c,j,out),

    dw_j = (c_j A_j - W_j sum_l c_l A_l)/Q, Q = sum_k u_k A_k (as
    channel_flow_forcing). The loop time is held: under 'none' the total flow
    changes, and the change of the loop transit that a loop of fixed volume
    would then have is omitted.

    sys2 an r-z System2D with its critical state and a precursor family;
    0 <= order <= m_max. omega_rad_s: a finite real scalar >= 0 (rad/s; bool
    refused). Required at order 0 of a mixed inlet when the order's weights
    are not all zero, no default; elsewhere optional, without effect on b.

    Returns b_cos, b_sin (N,) complex, source_c_cos, source_c_sin (C, n_r,
    n_z) (their precursor parts, for fv2d.solve), omega_rad_s (None if not
    given), order, m_max, solved
    (False when the order's weights are all zero), weights_cos and
    weights_sin (n_r,) of the order, form, redistribution, areas, area_set,
    area_rest, conserved_coefficient, max_abs_b (over both) and definition.
    fv2d is imported here only."""
    fv2d = _rz_flow_system(sys2, 'rz_flow_forcing', state=True)
    source = _check_rz_flow_source(source, 'rz_flow_forcing')
    m_max = _nonnegative_int(m_max, 'm_max')
    m = _rz_order(order, m_max)
    wts = _rz_weights(fv2d, sys2, source, m_max)
    delayed = m == 0 and _rz_solved(wts, 0)
    w = _flow_omega(omega_rad_s, delayed and sys2.inlet == 'mixed',
                    'rz_flow_forcing')
    x0 = sys2.pack(sys2.phi0, sys2.c0)
    bc, bs = _rz_order_forcing(fv2d, sys2, source, wts, m, x0)
    if delayed:
        bc = _delayed_weight_forcing(sys2, bc,
                                     _mixed_weight_rows(sys2, wts['cos'][0]), w)
    return dict(b_cos=bc, b_sin=bs, source_c_cos=sys2.unpack(bc)[1],
                source_c_sin=sys2.unpack(bs)[1], omega_rad_s=w, order=m,
                m_max=m_max,
                solved=_rz_solved(wts, m), weights_cos=wts['cos'][m].copy(),
                weights_sin=wts['sin'][m].copy(), form=wts['form'],
                redistribution=source.redistribution, areas=wts['areas'],
                area_set=wts['area_set'], area_rest=wts['area_rest'],
                conserved_coefficient=wts['conserved_coefficient'],
                max_abs_b=float(max(np.abs(bc).max(), np.abs(bs).max())),
                definition=_RZ_FLOW_FORCING_DEFINITION)


def _adjoint_backward_error(A, Y: np.ndarray, R: np.ndarray) -> np.ndarray:
    """(D,) componentwise (Oettli-Prager) backward error of each y_d against
    A^T: max_i |A^T y - r|_i/(|A^T| |y| + |r|)_i (0 where the denominator is
    0)."""
    at = A.T.tocsr()
    num = np.abs(at@Y-R)
    den = abs(at)@np.abs(Y)+np.abs(R)
    ratio = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return ratio.max(axis=0)


def rz_flow_transfers(sys2, detectors, source, omega_rad_s, *, m_max,
                      checkpoints=None, method: str = 'adjoint') -> dict:
    """The detector transfer of a flow source (a ring or a channel section)
    on an r-z fv2d system per unit delta_u (cm/s) at the omega axis (rad/s,
    a nonempty 1-D array, each finite and > 0) (V9c-M3):

        h_d(omega) = E_d N_d sum_(m=0)^(m_max) [c_d,m y_d,m^T b_c,m
                                               + s_d,m y_d,m^T b_s,m],
        y_d,m = A_m(omega)^{-T} r_d,m,

    b of rz_flow_forcing at each omega of the axis (it depends on omega at
    order 0 of a mixed inlet only: h_c(omega) on the change of the outlet
    mixing weights, h_c(0) on all else; the loop time held, the loop-transit
    change of a loop of fixed volume omitted under 'none'), A_m =
    sys2.block(omega, order=m) factored by
    scipy splu (permc_spec fv2d.PERMC_SPEC) and solved transposed (method
    'adjoint', default), or r_d,m^T x with x = fv2d.solve(sys2, omega,
    source_c=<b's precursor part>, order=m)['x'] per cos and sin (method
    'forward'); r_d,m, c_d,m, s_d,m from fv2d.rz_detector_rows(sys2,
    detectors, m, m_max=m_max), y0 of its order 0; N_d = 1/y0_d for 'own'
    detectors, else 1; E_d = d.electronics_factor(omega). detectors
    modal disk detectors (DiskInCoreDetector, DiskPatchDetector,
    DiskStandoffDetector; fv2d's refusals pass through). Orders whose
    weights are all zero are not solved (a ring: order 0 only).
    checkpoints: orders M <= m_max at which the partial sums over m <= M
    are kept.

    Returns h (F, D) complex, h_checkpoints (Q, F, D) (Q the checkpoint
    count; (0, F, D) when None), checkpoints, orders_solved, m_max, y0 (D,),
    backward_error (adjoint (F, m_max + 1, D) against A_m^T; forward (F,
    m_max + 1), the larger of the cos and sin solves; zeros at orders not
    solved) with backward_error_axes, omega_rad_s, f_hz,
    verified_band_rad_s, below_verified_band and above_verified_band,
    advected_above_omega_res (F,) (omega above fv2d.advected_omega_res,
    every omega when that bound is None; reported, not refused) with
    advected_omega_res, exact_route_checked (F,) all False with
    exact_route_note, forcing (the weights and areas, max_abs_b per solved
    order, the maximum over the omega axis), the source, detector and system
    descriptions, method, solver,
    units, conventions and definition. fv2d is imported here only."""
    fv2d = _rz_flow_system(sys2, 'rz_flow_transfers', state=True)
    source = _check_rz_flow_source(source, 'rz_flow_transfers')
    if not isinstance(method, str) or method not in _FLOW_METHODS:
        raise ValueError(f'method must be one of {_FLOW_METHODS}, got '
                         f'{method!r}')
    m_max = _nonnegative_int(m_max, 'm_max')
    cps = _rz_checkpoints(checkpoints, m_max)
    f, omega = spectra.frequency_axes(omega_rad_s)
    try:
        dets = tuple(detectors)
    except TypeError:
        dets = detectors
    first = fv2d.rz_detector_rows(sys2, dets, 0, m_max=m_max)
    dets = tuple(dets)
    y0 = np.array(first['y0'], dtype=float)
    own = np.array(first['own'], dtype=bool)
    wts = _rz_weights(fv2d, sys2, source, m_max)
    x0 = sys2.pack(sys2.phi0, sys2.c0)
    import scipy.sparse.linalg as spla
    nd, nf, M1 = len(dets), omega.size, m_max+1
    acc = np.zeros((nf, nd), dtype=complex)
    raw_cp = np.zeros((len(cps), nf, nd), dtype=complex)
    be = np.zeros((nf, M1, nd)) if method == 'adjoint' else np.zeros((nf, M1))
    solved, max_b = [], []
    for m in range(M1):
        if _rz_solved(wts, m):
            solved.append(m)
            bc0, bs = _rz_order_forcing(fv2d, sys2, source, wts, m, x0)
            weight_rows = (_mixed_weight_rows(sys2, wts['cos'][0]) if m == 0
                           else None)
            top = float(np.abs(bs).max())
            rr = first if m == 0 else fv2d.rz_detector_rows(sys2, dets, m,
                                                             m_max=m_max)
            rows = rr['rows']
            cf = np.asarray(rr['cos'], dtype=float)
            sf = np.asarray(rr['sin'], dtype=float)
            has_s = bool(np.any(bs != 0.0))
            if method == 'adjoint':
                R = np.ascontiguousarray(rows.T.astype(complex))
            else:
                src_s = sys2.unpack(bs)[1]
            for k, w in enumerate(omega):
                w = float(w)
                bc = _delayed_weight_forcing(sys2, bc0, weight_rows, w)
                top = max(top, float(np.abs(bc).max()))
                has_c = bool(np.any(bc != 0.0))
                if method == 'adjoint':
                    A = sys2.block(w, order=m)
                    lu = spla.splu(A, permc_spec=fv2d.PERMC_SPEC)
                    Y = lu.solve(R, trans='T').reshape(R.shape)
                    be[k, m] = _adjoint_backward_error(A, Y, R)
                    rc = Y.T@bc if has_c else np.zeros(nd, dtype=complex)
                    rs = Y.T@bs if has_s else np.zeros(nd, dtype=complex)
                    del lu
                else:
                    rc = np.zeros(nd, dtype=complex)
                    rs = np.zeros(nd, dtype=complex)
                    e = 0.0
                    if has_c:
                        sol = fv2d.solve(sys2, w, source_c=sys2.unpack(bc)[1],
                                         order=m)
                        rc = rows@sol['x']
                        e = max(e, float(sol['backward_error']))
                    if has_s:
                        sol = fv2d.solve(sys2, w, source_c=src_s, order=m)
                        rs = rows@sol['x']
                        e = max(e, float(sol['backward_error']))
                    be[k, m] = e
                acc[k] = acc[k]+(cf*rc+sf*rs)
                if not np.all(np.isfinite(acc[k])) or \
                        not np.all(np.isfinite(be[k, m])):
                    raise FloatingPointError(f'non-finite r-z flow transfer at '
                                             f'omega = {w}, order {m}')
            max_b.append(top)
        if m in cps:
            raw_cp[cps.index(m)] = acc

    def finish(raw: np.ndarray) -> np.ndarray:
        out = np.array(raw, dtype=complex)
        for j, d in enumerate(dets):
            if own[j]:
                out[..., j] = out[..., j]/y0[j]
            if d.electronics is not None:
                out[..., j] = out[..., j]*np.asarray(d.electronics_factor(omega),
                                                     dtype=complex)
        return out

    h = finish(acc)
    h_cp = finish(raw_cp)
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(h_cp)):
        raise FloatingPointError('non-finite r-z flow transfer')
    res = fv2d.advected_omega_res(sys2)
    bound = res['omega_res_rad_s']
    above = (np.ones(nf, dtype=bool) if bound is None else omega > bound)
    flags = spectra.band_flags(omega, sys2.verified_band_rad_s)
    forcing = dict(form=wts['form'], redistribution=source.redistribution,
                   weights_cos=wts['cos'], weights_sin=wts['sin'],
                   areas=wts['areas'], area_set=wts['area_set'],
                   area_rest=wts['area_rest'],
                   conserved_coefficient=wts['conserved_coefficient'],
                   columns=wts['columns'], rest_columns=wts['rest_columns'],
                   source_weights=wts['source_weights'],
                   orders_solved=list(solved), max_abs_b=max_b,
                   definition=_RZ_FLOW_FORCING_DEFINITION)
    units = [f'({d.unit()}) per cm/s of delta_u' for d in dets]
    return dict(h=h, h_checkpoints=h_cp, checkpoints=list(cps),
                orders_solved=list(solved), m_max=m_max, y0=y0,
                backward_error=be,
                backward_error_axes=(('f', 'order', 'detector')
                                     if method == 'adjoint' else
                                     ('f', 'order')),
                omega_rad_s=omega, f_hz=f,
                verified_band_rad_s=tuple(sys2.verified_band_rad_s), **flags,
                advected_above_omega_res=above, advected_omega_res=res,
                exact_route_checked=np.zeros(nf, dtype=bool),
                exact_route_note=_RZ_FLOW_EXACT_ROUTE_NOTE,
                forcing=forcing, source=source.describe(),
                detectors=[d.describe() for d in dets],
                system=sys2.describe(), method=method,
                solver=('per order m and omega one splu (COLAMD) of '
                        'sys2.block(omega, order=m); ' +
                        ('adjoint: y_d,m = A_m^{-T} r_d,m (transposed solve)'
                         if method == 'adjoint' else
                         'forward: fv2d.solve(order=m) per cos and sin')),
                units=units, conventions=spectra.conventions(),
                definition=_RZ_FLOW_TRANSFER_DEFINITION)


# ---------------------------------------------------------------------------
# P1s: the labeled synthetic bubble stream
# ---------------------------------------------------------------------------

GRAVITY_CM_S2 = 980.665
"""Standard gravity (cm/s^2) of the buoyant slip laws."""

RE_MAX = 1.0
"""Largest bubble Reynolds number rho_l u_slip d/mu accepted under the
buoyant slip laws ('stokes', 'hadamard'): creeping flow; refused above."""

SYNTHETIC_SLIP_LAWS = ('none', 'table', 'stokes', 'hadamard')
"""Slip laws of the synthetic bubble classes: 'none' (u_slip = 0), 'table'
(the class's slip_cm_s, signed along the flow), 'stokes' ((rho_l - rho_g)
g d^2/(18 mu)) and 'hadamard' (Hadamard-Rybczynski, inviscid gas, (rho_l -
rho_g) g d^2/(12 mu))."""

SYNTHETIC_FORMS = ('point', 'sphere')
"""Axial form factors of a synthetic bubble: 'point' (F = 1) and 'sphere'
(F(z) = 3 (sin z - z cos z)/z^3, z = k_c d_c/2, F(0) = 1)."""

SYNTHETIC_ORIENTATIONS = ('up', 'down')
"""Flow orientations of the buoyant slip laws: 'up' (u_c = u + u_slip) or
'down' (u_c = u - u_slip)."""

SYNTHETIC_NOTE = ('synthetic: no bubble size, rate, slip value or stripping '
                  'efficiency is given in the MSRE reports ([ornl2315] '
                  '`:122-123`, `:218-223`; [ornl2318] `:231-233`)')
"""The label every synthetic population carries (card TASK-20261025-07,
addendum J): [ornl2315] = docs/kb/sources/fry-1968-ornltm2315.md,
[ornl2318] = docs/kb/sources/robinson-fry-1969-ornltm2318.md."""

_SYNTHETIC_SOURCES = dict(
    ornl2315='docs/kb/sources/fry-1968-ornltm2315.md',
    ornl2318='docs/kb/sources/robinson-fry-1969-ornltm2318.md',
    survival=('[ornl2315] `:104`: the earlier "bubble stripping efficiency" '
              'of 50-100 % (p. 4) is not defined per pass, so the input is '
              'the per-pass survival probability q itself'),
    dispersion=('[ornl2318] `:231-233`: the plug-flow humps are absent from '
                'the data (p. 39, mixing suspected): the gamma loop law is '
                'the dispersive option, plug its sharp-peak limit'))

_SYNTHETIC_FORM_SERIES_RADIUS = 1.0
_SYNTHETIC_FORM_SERIES = tuple((-1)**m*6.0*(m+1)/math.factorial(2*m+3)
                               for m in range(16))

_SYNTHETIC_DRAW_ORDER = dict(
    generator='numpy.random.Generator(numpy.random.PCG64(seed_sequence))',
    per_class=('for c = 0..C-1 in the given order: count_c = '
               'rng.poisson(nu_c*T); t = rng.uniform(0.0, T, count_c); then, '
               'only when q > 0, K = rng.geometric(1.0 - q, count_c); then, '
               "only when q > 0 and loop_law == 'gamma', g = "
               'rng.gamma(n, loop_time_s/n, size=int(K.sum()) - count_c); at '
               'q = 0 nothing more is drawn (K = 1)'),
    gamma_assignment=('g is assigned bubble by bubble, then pass by pass: '
                      'bubble n takes the next K_n - 1 values, g_n,j the loop '
                      'transit after its pass j (j = 0..K_n - 2)'),
    T='T = N/fs')

_SYNTHETIC_PASS_TIMES = (
    "tau_n,p (s) formed in double before any phase: q = 0: t_n; 'plug': "
    "t_n + p*T_c; 'gamma': (t_n + p*Lc) + S_n,p with Lc = L/u_c and S_n,0 = "
    '0.0, S_n,p = S_n,p-1 + g_n,p-1 (sequential, numpy.cumsum of the '
    "bubble's own draws); p = 0..K_n - 1")

_SYNTHETIC_SUMMATION = (
    'per class, the pass times flattened bubble by bubble, pass by pass; A_c,j '
    '= sum over chunks of max(1, synthesis._CHUNK//|B|) pass times of '
    'numpy.exp(-1j*numpy.outer(omega, tau_chunk)).sum(axis=1), chunk sums '
    'added in order (omega = spectra.TWO_PI*f_band); X_band = sum_c (in '
    'class order) fs*H_c*(a_c*F_c(omega)*A_c)[:, None]')


@dataclasses.dataclass(frozen=True)
class SyntheticBubbleClass:
    """One bubble size class of a synthetic population (frozen; validated at
    construction, ValueError naming the input): diameter_cm finite > 0;
    fraction p_c finite > 0 (the class's share of the injection rate; the
    population requires |sum p_c - 1| <= 1e-12, never renormalized);
    slip_cm_s finite (signed along the flow) or None: required by the
    'table' slip law and refused by the other laws (the population checks
    that)."""
    diameter_cm: float
    fraction: float
    slip_cm_s: float | None = None

    def __post_init__(self):
        object.__setattr__(self, 'diameter_cm',
                           _positive_real(self.diameter_cm, 'diameter_cm'))
        object.__setattr__(self, 'fraction',
                           _positive_real(self.fraction, 'fraction'))
        if self.slip_cm_s is not None:
            object.__setattr__(self, 'slip_cm_s',
                               _real_number(self.slip_cm_s, 'slip_cm_s'))


def _frozen(a) -> np.ndarray:
    a = np.array(a, dtype=float)
    a.flags.writeable = False
    return a


@dataclasses.dataclass(frozen=True, eq=False)
class SyntheticBubblePopulation:
    """A labeled synthetic bubble population (frozen; build it with
    synthetic_population(), which validates every input). Per-class arrays
    (C,) in the order of classes: diameter_cm, fraction, nu_c (1/s), V_c
    (cm^3), v_c (cm), u_slip, u_c (cm/s), Re (None without fluid data),
    a_c = v_c/u_c (s), core_time_s = L/u_c (s), T_c = L/u_c + loop_time_s
    (None at q = 0), alpha_c; alpha their sum. See synthetic_population()
    for the model."""
    classes: tuple
    rate_per_s: float
    area_cm2: float
    salt_speed_cm_s: float
    core_length_cm: float
    slip: str
    liquid_density_g_cm3: float | None
    gas_density_g_cm3: float
    viscosity_g_cm_s: float | None
    orientation: str
    form: str
    pass_survival_probability: float
    loop_time_s: float | None
    loop_law: str
    loop_stages: int | None
    diameter_cm: np.ndarray
    fraction: np.ndarray
    nu_c: np.ndarray
    V_c: np.ndarray
    v_c: np.ndarray
    u_slip: np.ndarray
    u_c: np.ndarray
    Re: np.ndarray | None
    a_c: np.ndarray
    core_time_s: np.ndarray
    T_c: np.ndarray | None
    alpha_c: np.ndarray
    alpha: float

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def describe(self) -> dict:
        """Every input, law and definition, with its grounding status (all
        labeled assumptions: SYNTHETIC_NOTE) and the per-class values."""
        status = 'labeled assumption'
        q = self.pass_survival_probability
        cls = [dict(diameter_cm=c.diameter_cm, fraction=c.fraction,
                    slip_cm_s=c.slip_cm_s) for c in self.classes]

        def lst(a):
            return None if a is None else [float(v) for v in a]
        return dict(
            synthetic=SYNTHETIC_NOTE,
            sources=dict(_SYNTHETIC_SOURCES),
            status=status,
            classes=dict(status=status, value=cls),
            rate_per_s=dict(status=status, value=self.rate_per_s,
                            note='injection rate of bubbles entering the core '
                                 'for the first time'),
            area_cm2=dict(status=status, value=self.area_cm2,
                          note='transverse area over which the 1-D void '
                               'fraction is averaged'),
            salt_speed_cm_s=dict(value=self.salt_speed_cm_s),
            core_length_cm=dict(value=self.core_length_cm),
            slip=dict(status=status, law=self.slip,
                      liquid_density_g_cm3=self.liquid_density_g_cm3,
                      gas_density_g_cm3=self.gas_density_g_cm3,
                      viscosity_g_cm_s=self.viscosity_g_cm_s,
                      orientation=self.orientation,
                      orientation_note=('applies to the buoyant laws only; '
                                        "'none' and 'table' give u_c = u + "
                                        'u_slip'),
                      gravity_cm_s2=GRAVITY_CM_S2, re_max=RE_MAX,
                      definition=_SYNTHETIC_SLIP_DEFINITION),
            form=dict(status=status, value=self.form,
                      definition=_SYNTHETIC_FORM_DEFINITION),
            pass_survival_probability=dict(
                status=status, value=q,
                note=('q, the probability that a bubble survives a pass at the '
                      'free surface (1 - q stripped); q = 0 is the single '
                      'pass')),
            loop=dict(status=status, loop_time_s=self.loop_time_s,
                      loop_law=self.loop_law, loop_stages=self.loop_stages,
                      note=('the bubble\'s loop transit, one law for all '
                            'classes; ignored and recorded as None at q = 0')),
            per_class=dict(nu_c=lst(self.nu_c), V_c=lst(self.V_c),
                           v_c=lst(self.v_c), u_slip=lst(self.u_slip),
                           u_c=lst(self.u_c), Re=lst(self.Re),
                           a_c=lst(self.a_c), core_time_s=lst(self.core_time_s),
                           T_c=lst(self.T_c), alpha_c=lst(self.alpha_c)),
            alpha=self.alpha,
            definitions=dict(population=_SYNTHETIC_POPULATION_DEFINITION,
                             recirculation=_SYNTHETIC_RECIRCULATION_DEFINITION,
                             csd=_SYNTHETIC_CSD_DEFINITION,
                             records=_SYNTHETIC_RECORDS_DEFINITION))


_SYNTHETIC_POPULATION_DEFINITION = (
    'nu_c = nu p_c (|sum p_c - 1| <= 1e-12, never renormalized); V_c = pi '
    'd_c^3/6; v_c = V_c/A; a_c = v_c/u_c; one pass of class c at speed u_c '
    'has the void-fraction amplitude a_c F_c(k_c) exp(-i k_c x) exp(-i omega '
    't_n), k_c = omega/u_c; K_n >= 1 passes per injected bubble, P(K >= j + '
    '1) = q^j; alpha_c = nu_c v_c/((1 - q) u_c)')
_SYNTHETIC_SLIP_DEFINITION = (
    "'none' u_slip = 0; 'table' the class's slip_cm_s; 'stokes' (rho_l - "
    "rho_g) g d^2/(18 mu); 'hadamard' (rho_l - rho_g) g d^2/(12 mu); "
    "buoyant laws: 'up' u_c = u + u_slip, 'down' u_c = u - u_slip, Re = rho_l "
    "u_slip d/mu <= RE_MAX; 'none' and 'table': u_c = u + u_slip; every u_c "
    'finite and > 0')
_SYNTHETIC_FORM_DEFINITION = (
    "'point' F = 1; 'sphere' F(z) = 3 (sin z - z cos z)/z^3, z = k_c d_c/2 = "
    'omega d_c/(2 u_c), F(0) = 1 (the series sum_m (-1)^m 6 (m + 1) '
    'z^(2m)/(2m + 3)! for |z| < 1, 16 terms)')
_SYNTHETIC_RECIRCULATION_DEFINITION = (
    "G_c(omega): q = 0 exactly 1.0; 'plug' (1 + q)/|1 - q exp(-i omega "
    "T_c)|^2, T_c = L/u_c + loop_time_s; 'gamma' (1 - q^2 |phi_c|^2)/((1 - q) "
    '|1 - q phi_c|^2), phi_c = exp(-i omega L/u_c) (1 + i omega '
    'loop_time_s/n)^(-n) (the loop law of the continuum, log form)')
_SYNTHETIC_CSD_DEFINITION = (
    's_c(omega) = 2 nu_c a_c^2 F_c(k_c)^2 G_c(omega); S_y = sum_c g_c g_c^H + '
    'S_e, g_c = sqrt(s_c) h_c (classes independent: powers add; each term '
    'exactly Hermitian)')
_SYNTHETIC_RECORDS_DEFINITION = (
    'X_d,j = fs sum_c a_c F_c(omega_j) h_c,d(omega_j) sum_{n in c} '
    'sum_{p=0}^{K_n - 1} exp(-i omega_j tau_n,p) on the band, 0 elsewhere; x '
    '= irfft(X, n=N); every pass superposed directly; expected CSD on the '
    'band: s_c with G_c, without S_e (exact on the FFT grid, which is '
    'periodic); no detector noise drawn')


def synthetic_form_factor(z) -> np.ndarray:
    """The sphere's axial form factor F(z) = 3 (sin z - z cos z)/z^3 (F(0)
    = 1, even in z), array in, array out (same shape, float): the series
    sum_m (-1)^m 6 (m + 1) z^(2m)/(2m + 3)! (16 terms, Horner in z^2) where
    |z| < 1, the closed form elsewhere. z real and finite (ValueError
    otherwise)."""
    a = np.asarray(z)
    if a.dtype == bool or np.iscomplexobj(a) or not np.issubdtype(
            a.dtype, np.number):
        raise ValueError('z must be a real array (z = k d/2)')
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise ValueError('z must be finite')
    out = np.empty(a.shape)
    small = np.abs(a) < _SYNTHETIC_FORM_SERIES_RADIUS
    w = a[small]*a[small]
    acc = np.full(w.shape, _SYNTHETIC_FORM_SERIES[-1])
    for coef in _SYNTHETIC_FORM_SERIES[-2::-1]:
        acc = acc*w + coef
    out[small] = acc
    zb = a[~small]
    out[~small] = 3.0*(np.sin(zb) - zb*np.cos(zb))/zb**3
    return out


def _synthetic_survival(value) -> float:
    q = _real_number(value, 'pass_survival_probability')
    if not 0.0 <= q < 1.0:
        raise ValueError(f'pass_survival_probability must lie in [0, 1), got '
                         f'{q!r} (q = 0 is the single pass)')
    return q


def _synthetic_loop_law(loop_law, loop_stages):
    if not isinstance(loop_law, str) or loop_law not in LOOP_LAWS:
        raise ValueError(f'loop_law must be one of {LOOP_LAWS}, got '
                         f'{loop_law!r}')
    if loop_law == 'gamma':
        n = loop_stages
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
            raise ValueError(f"loop_stages must be an integer >= 1 for the "
                             f"'gamma' law, not {type(n).__name__}")
        if n < 1:
            raise ValueError(f"loop_stages must be >= 1 for the 'gamma' law, "
                             f'got {n}')
        return loop_law, int(n)
    if loop_stages is not None:
        raise ValueError(f"loop_stages takes no value for the 'plug' law, got "
                         f'{loop_stages!r}')
    return loop_law, None


def _synthetic_loop_time(loop_time_s, loop_law: str) -> float:
    """The loop transit at q > 0: required; >= 0 under 'plug', > 0 under
    'gamma' (its own time scale)."""
    if loop_time_s is None:
        raise ValueError('loop_time_s is required when '
                         'pass_survival_probability > 0 (the bubble\'s loop '
                         'transit, s)')
    if loop_law == 'gamma':
        return _positive_real(loop_time_s, 'loop_time_s')
    return _nonnegative_real(loop_time_s, 'loop_time_s')


def synthetic_recirculation_gain(omega_rad_s, pass_survival_probability, *,
                                 core_time_s, loop_time_s, loop_law='plug',
                                 loop_stages=None) -> np.ndarray:
    """The cluster gain G(omega) (F,) of a recirculating bubble class at
    the omega axis (rad/s, each > 0), q = pass_survival_probability in [0,
    1):

    * q = 0: exactly 1.0 (the single pass; the times may be None);
    * 'plug': (1 + q)/|1 - q exp(-i omega T_c)|^2, T_c = core_time_s +
      loop_time_s (the original closed form; loop_time_s >= 0);
    * 'gamma' (loop_stages n >= 1, loop_time_s > 0): (1 - q^2
      |phi_c|^2)/((1 - q) |1 - q phi_c|^2), phi_c = exp(-i omega
      core_time_s) (1 + i omega loop_time_s/n)^(-n) (log form).

    core_time_s = L/u_c > 0. At q > 0 the times are required. Every refusal
    raises ValueError naming the input."""
    omega = spectra.frequency_axes(omega_rad_s)[1]
    q = _synthetic_survival(pass_survival_probability)
    law, n = _synthetic_loop_law(loop_law, loop_stages)
    if q == 0.0:
        if core_time_s is not None:
            _positive_real(core_time_s, 'core_time_s')
        if loop_time_s is not None:
            _nonnegative_real(loop_time_s, 'loop_time_s')
        return np.ones(omega.size)
    core = _positive_real(core_time_s, 'core_time_s')
    tau = _synthetic_loop_time(loop_time_s, law)
    if law == 'plug':
        t_c = core + tau
        d = 1.0 - q*np.exp(-1j*omega*t_c)
        return (1.0 + q)/(d.real**2 + d.imag**2)
    phi = np.exp(-1j*omega*core)*_phi(omega, tau, 'gamma', n)
    mod2 = phi.real**2 + phi.imag**2
    d = 1.0 - q*phi
    return (1.0 - q*q*mod2)/((1.0 - q)*(d.real**2 + d.imag**2))


def synthetic_population(classes, *, rate_per_s, area_cm2, salt_speed_cm_s,
                         core_length_cm, slip='none',
                         liquid_density_g_cm3=None, gas_density_g_cm3=0.0,
                         viscosity_g_cm_s=None, orientation='up',
                         form='point', pass_survival_probability=0.0,
                         loop_time_s=None, loop_law='plug',
                         loop_stages=None) -> SyntheticBubblePopulation:
    """A labeled synthetic bubble population (SYNTHETIC_NOTE: the MSRE
    reports give no bubble parameter). Core coordinate x in [0, L] along
    the flow, L = core_length_cm (> 0); salt speed u = salt_speed_cm_s (>=
    0); classes c = 0..C-1 (SyntheticBubbleClass, nonempty) in the given
    order.

    * M1: rate_per_s nu > 0 of first entries; fractions p_c > 0 with |sum
      p_c - 1| <= 1e-12 (never renormalized); nu_c = nu p_c; V_c = pi
      d_c^3/6; v_c = V_c/A, A = area_cm2 > 0.
    * M2 slip (SYNTHETIC_SLIP_LAWS): 'none' 0; 'table' each class's
      slip_cm_s (required there, refused under the other laws); 'stokes'
      (rho_l - rho_g) g d^2/(18 mu); 'hadamard' (rho_l - rho_g) g d^2/(12
      mu); g = GRAVITY_CM_S2, rho_l = liquid_density_g_cm3 > rho_g =
      gas_density_g_cm3 >= 0, mu = viscosity_g_cm_s > 0 (both required by
      the buoyant laws). Buoyant laws: orientation 'up' u_c = u + u_slip,
      'down' u_c = u - u_slip, and Re_c = rho_l u_slip d_c/mu <= RE_MAX
      (refused above); 'none' and 'table': u_c = u + u_slip (orientation
      validated, not used). Every u_c finite and > 0. Re is reported for
      'none' and 'table' when rho_l and mu are both given (with |u_slip|;
      not refused), else None.
    * M3 one pass: a_c = v_c/u_c (s); form 'point' (F = 1) or 'sphere'
      (synthetic_form_factor at z = omega d_c/(2 u_c)).
    * M4 recirculation: q = pass_survival_probability in [0, 1) (q = 0 the
      single pass); K_n >= 1 passes, P(K >= j + 1) = q^j; at q > 0
      loop_time_s is required (>= 0 under loop_law 'plug', > 0 under
      'gamma' with loop_stages n >= 1), core_time_s = L/u_c, T_c =
      core_time_s + loop_time_s; at q = 0 loop_time_s is ignored and
      recorded as None (T_c None). alpha_c = nu_c v_c/((1 - q) u_c), alpha
      = sum alpha_c.

    Every refusal raises ValueError naming the input."""
    kinds = SyntheticBubbleClass
    if isinstance(classes, kinds):
        classes = (classes,)
    try:
        classes = tuple(classes)
    except TypeError:
        raise ValueError('classes must be a nonempty sequence of '
                         'SyntheticBubbleClass') from None
    if not classes:
        raise ValueError('classes must be a nonempty sequence of '
                         'SyntheticBubbleClass (got none)')
    for i, c in enumerate(classes):
        if not isinstance(c, kinds):
            raise ValueError(f'classes[{i}] must be a SyntheticBubbleClass, '
                             f'got {type(c).__name__}')
    nu = _positive_real(rate_per_s, 'rate_per_s')
    area = _positive_real(area_cm2, 'area_cm2')
    u = _nonnegative_real(salt_speed_cm_s, 'salt_speed_cm_s')
    length = _positive_real(core_length_cm, 'core_length_cm')
    if not isinstance(slip, str) or slip not in SYNTHETIC_SLIP_LAWS:
        raise ValueError(f'slip must be one of {SYNTHETIC_SLIP_LAWS}, got '
                         f'{slip!r}')
    if not isinstance(orientation, str) or \
            orientation not in SYNTHETIC_ORIENTATIONS:
        raise ValueError(f'orientation must be one of '
                         f'{SYNTHETIC_ORIENTATIONS}, got {orientation!r}')
    if not isinstance(form, str) or form not in SYNTHETIC_FORMS:
        raise ValueError(f'form must be one of {SYNTHETIC_FORMS}, got '
                         f'{form!r}')
    q = _synthetic_survival(pass_survival_probability)
    law, n = _synthetic_loop_law(loop_law, loop_stages)
    tau = _synthetic_loop_time(loop_time_s, law) if q > 0 else None
    rho_g = _nonnegative_real(gas_density_g_cm3, 'gas_density_g_cm3')
    rho_l = mu = None
    if liquid_density_g_cm3 is not None:
        rho_l = _positive_real(liquid_density_g_cm3, 'liquid_density_g_cm3')
        if not rho_l > rho_g:
            raise ValueError(f'liquid_density_g_cm3 {rho_l!r} must exceed '
                             f'gas_density_g_cm3 {rho_g!r}')
    if viscosity_g_cm_s is not None:
        mu = _positive_real(viscosity_g_cm_s, 'viscosity_g_cm_s')
    buoyant = slip in ('stokes', 'hadamard')
    if buoyant and (rho_l is None or mu is None):
        missing = [k for k, v in (('liquid_density_g_cm3', rho_l),
                                  ('viscosity_g_cm_s', mu)) if v is None]
        raise ValueError(f"slip law {slip!r} needs the fluid data: "
                         f"{', '.join(missing)} missing")
    p = np.array([c.fraction for c in classes])
    total = math.fsum(float(v) for v in p)
    if abs(total - 1.0) > 1e-12:
        raise ValueError(f'class fractions must sum to 1 within 1e-12 (never '
                         f'renormalized), got sum {total!r}')
    d = np.array([c.diameter_cm for c in classes])
    for i, c in enumerate(classes):
        if slip == 'table' and c.slip_cm_s is None:
            raise ValueError(f"classes[{i}].slip_cm_s is required by the "
                             "'table' slip law")
        if slip != 'table' and c.slip_cm_s is not None:
            raise ValueError(f'classes[{i}].slip_cm_s is given with the slip '
                             f"law {slip!r} (only 'table' takes it)")
    if slip == 'none':
        u_slip = np.zeros(d.size)
    elif slip == 'table':
        u_slip = np.array([c.slip_cm_s for c in classes])
    else:
        div = 18.0 if slip == 'stokes' else 12.0
        u_slip = (rho_l - rho_g)*GRAVITY_CM_S2*d*d/(div*mu)
    re = None
    if buoyant:
        re = rho_l*u_slip*d/mu
        for i in range(d.size):
            if not re[i] <= RE_MAX:
                raise ValueError(f'classes[{i}]: Reynolds number '
                                 f'{float(re[i])!r} exceeds RE_MAX = {RE_MAX} '
                                 f'under the {slip!r} slip law (diameter_cm '
                                 f'{float(d[i])!r})')
        u_c = u + u_slip if orientation == 'up' else u - u_slip
    else:
        if rho_l is not None and mu is not None:
            re = rho_l*np.abs(u_slip)*d/mu
        u_c = u + u_slip
    for i in range(d.size):
        if not (np.isfinite(u_c[i]) and u_c[i] > 0):
            raise ValueError(f'classes[{i}]: the bubble speed u_c = '
                             f'{float(u_c[i])!r} cm/s must be finite and > 0 '
                             f'(salt speed {u!r}, slip {float(u_slip[i])!r}, '
                             f'orientation {orientation!r})')
    nu_c = nu*p
    v_big = math.pi*d**3/6.0
    v_c = v_big/area
    a_c = v_c/u_c
    core = length/u_c
    t_c = None if q == 0.0 else core + tau
    alpha_c = nu_c*v_c/((1.0 - q)*u_c)
    return SyntheticBubblePopulation(
        classes=classes, rate_per_s=nu, area_cm2=area, salt_speed_cm_s=u,
        core_length_cm=length, slip=slip, liquid_density_g_cm3=rho_l,
        gas_density_g_cm3=rho_g, viscosity_g_cm_s=mu,
        orientation=orientation, form=form, pass_survival_probability=q,
        loop_time_s=tau, loop_law=law, loop_stages=n,
        diameter_cm=_frozen(d), fraction=_frozen(p), nu_c=_frozen(nu_c),
        V_c=_frozen(v_big), v_c=_frozen(v_c), u_slip=_frozen(u_slip),
        u_c=_frozen(u_c), Re=None if re is None else _frozen(re),
        a_c=_frozen(a_c), core_time_s=_frozen(core),
        T_c=None if t_c is None else _frozen(t_c), alpha_c=_frozen(alpha_c),
        alpha=float(math.fsum(float(v) for v in alpha_c)))


def _check_population(pop) -> SyntheticBubblePopulation:
    if not isinstance(pop, SyntheticBubblePopulation):
        raise ValueError('pop must be a SyntheticBubblePopulation '
                         f'(synthetic_population()), got {type(pop).__name__}')
    return pop


def _class_form(pop: SyntheticBubblePopulation, c: int,
                omega: np.ndarray) -> np.ndarray:
    if pop.form == 'point':
        return np.ones(omega.size)
    return synthetic_form_factor(omega*pop.diameter_cm[c]/(2.0*pop.u_c[c]))


def _class_gain(pop: SyntheticBubblePopulation, c: int,
                omega: np.ndarray) -> np.ndarray:
    return synthetic_recirculation_gain(
        omega, pop.pass_survival_probability,
        core_time_s=float(pop.core_time_s[c]), loop_time_s=pop.loop_time_s,
        loop_law=pop.loop_law, loop_stages=pop.loop_stages)


def synthetic_class_weights(pop, omega_rad_s) -> np.ndarray:
    """The class weights (C, F) at the omega axis (rad/s, each > 0): the
    one-sided per-Hz PSD of class c's inlet void-fraction signal, s_c(omega)
    = 2 nu_c a_c^2 F_c(k_c)^2 G_c(omega) (Campbell with the cluster gain of
    synthetic_recirculation_gain)."""
    pop = _check_population(pop)
    omega = spectra.frequency_axes(omega_rad_s)[1]
    s = np.empty((pop.n_classes, omega.size))
    for c in range(pop.n_classes):
        f = _class_form(pop, c, omega)
        s[c] = 2.0*pop.nu_c[c]*pop.a_c[c]**2*f**2*_class_gain(pop, c, omega)
    return s


def slab_synthetic_class_transfers(system, detectors, terms, pop,
                                   omega_rad_s) -> dict:
    """Per class c, noise_field.field_csd(system, detectors, terms,
    noise_field.propagating(system, 1.0, u_p=pop.u_c[c]), omega_rad_s):
    returns H (C, F, D), each class's rank1_factor (the per-void transfer at
    S_in = 1, l = inf, u_p = u_c); propagating_unverified (C, F);
    exact_route_checked (C, F); unverified (F,) = their OR over classes;
    exact_route_all (F,) = their AND; records (the per-class field_csd
    results); omega_rad_s, f_hz.

    Refused (ValueError): a system whose kind is not 'flowing'; |system.u -
    pop.salt_speed_cm_s| > 1e-12 |system.u|; |system.mesh.length -
    pop.core_length_cm| > 1e-12 L. msrnoise.noise_field is imported inside
    this function only."""
    import msrnoise.noise_sim as _noise_sim
    _noise_sim.refuse_cell_system(system, 'void_noise.slab_synthetic_class_transfers')
    pop = _check_population(pop)
    kind = getattr(system, 'kind', None)
    if kind != 'flowing':
        raise ValueError(f'slab_synthetic_class_transfers takes a flowing '
                         f'noise system (noise_sim.flowing_system), got kind '
                         f'{kind!r}')
    omega = spectra.frequency_axes(omega_rad_s)[1]
    u_system = float(system.u)
    if abs(system.u - pop.salt_speed_cm_s) > 1e-12*abs(system.u):
        raise ValueError(f'the system\'s salt speed {u_system!r} cm/s must '
                         f'match the population\'s salt_speed_cm_s '
                         f'{pop.salt_speed_cm_s!r} within 1e-12 relative')
    length = float(system.mesh.length)
    if abs(length - pop.core_length_cm) > 1e-12*length:
        raise ValueError(f'the system\'s mesh length {length!r} cm must match '
                         f'the population\'s core_length_cm '
                         f'{pop.core_length_cm!r} within 1e-12 relative')
    import msrnoise.noise_field as noise_field
    records = []
    for c in range(pop.n_classes):
        records.append(noise_field.field_csd(
            system, detectors, terms,
            noise_field.propagating(system, 1.0, u_p=float(pop.u_c[c])),
            omega))
    H = np.stack([r['rank1_factor'] for r in records])
    flags = np.stack([np.asarray(r['propagating_unverified'], dtype=bool)
                      for r in records])
    checked = np.stack([np.asarray(r['exact_route_checked'], dtype=bool)
                        for r in records])
    return dict(omega_rad_s=omega, f_hz=omega/spectra.TWO_PI, H=H,
                propagating_unverified=flags, exact_route_checked=checked,
                unverified=flags.any(axis=0), exact_route_all=checked.all(axis=0),
                records=records, u_c=[float(v) for v in pop.u_c])


def _class_stack(H, C: int, size: int, name: str) -> np.ndarray:
    """H as a finite complex (C, F, D) array, D >= 1."""
    a = np.asarray(H)
    if a.dtype == bool or a.dtype == object or not np.issubdtype(
            a.dtype, np.number):
        raise ValueError(f'{name} must be a numeric (C, F, D) array')
    if a.ndim != 3 or a.shape[0] != C or a.shape[1] != size or a.shape[2] < 1:
        raise ValueError(f'{name} must have shape ({C}, {size}, D) with D >= 1 '
                         f'(one (F, D) transfer per class), got {a.shape}')
    a = np.array(a, dtype=complex)
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be finite at every class, omega and '
                         'detector')
    return a


def synthetic_bubble_csd(H_classes, pop, omega_rad_s, noise_csd=None) -> dict:
    """The analytic detector CSD of a synthetic population at the omega axis
    (rad/s, each > 0), from factors only (M5):

        S_y = sum_c g_c g_c^H + S_e,  g_c = sqrt(s_c) h_c,

    s_c the class weights (synthetic_class_weights), h_c = H_classes[c]
    (C, F, D) finite (e.g. slab_synthetic_class_transfers' H, or the
    caller's per-void transfers of that form), each g g^H exactly
    Hermitian; noise_csd the detector noise ((F, D, D) or a single (D, D)
    matrix, checked by spectra.check_csd) or None. Never K_T Sigma_p
    K_T^H.

    Returns f_hz, omega_rad_s, S_y (checked by spectra.check_csd), S_e,
    factors (C, F, D), class_weights (C, F), apsd, coherence, phase,
    n_classes, n_detectors, detector_noise, conventions, population
    (pop.describe()) and definition."""
    pop = _check_population(pop)
    f, omega = spectra.frequency_axes(omega_rad_s)
    h = _class_stack(H_classes, pop.n_classes, omega.size, 'H_classes')
    d = h.shape[2]
    s = synthetic_class_weights(pop, omega)
    factors = np.sqrt(s)[:, :, None]*h
    s_y = np.zeros((omega.size, d, d), dtype=complex)
    for c in range(pop.n_classes):
        s_y += _hermitian_outer(factors[c])
    if noise_csd is None:
        s_e = np.zeros((omega.size, d, d), dtype=complex)
    else:
        s_e = _detector_noise(noise_csd, omega.size, d, 'noise_csd')
        s_y = s_y + s_e
    s_y = spectra.check_csd(s_y, 'S_y')
    return dict(f_hz=f, omega_rad_s=omega, S_y=s_y, S_e=s_e, factors=factors,
                class_weights=s, apsd=spectra.apsd(s_y),
                coherence=spectra.coherence(s_y), phase=spectra.phase(s_y),
                n_classes=pop.n_classes, n_detectors=d,
                detector_noise=noise_csd is not None,
                conventions=conventions(), population=pop.describe(),
                definition=_SYNTHETIC_CSD_DEFINITION)


def _synthetic_pass_times(t: np.ndarray, K: np.ndarray, g, pop, c: int):
    """The pass times tau (sum K,) of one class, bubble by bubble, pass by
    pass (_SYNTHETIC_PASS_TIMES)."""
    if pop.pass_survival_probability == 0.0:
        return t.copy()
    total = int(K.sum())
    starts = np.cumsum(K) - K
    p = np.arange(total) - np.repeat(starts, K)
    rep = np.repeat(t, K)
    if pop.loop_law == 'plug':
        return rep + p*float(pop.T_c[c])
    s = np.zeros(total)
    goff = np.cumsum(K - 1) - (K - 1)
    for j in range(1, int(K.max()) if K.size else 0):
        sel = K > j
        s[starts[sel] + j] = s[starts[sel] + j - 1] + g[goff[sel] + j - 1]
    return rep + p*float(pop.core_time_s[c]) + s


def synthetic_bubble_train(H_band, pop, fs, N, band_hz, seed, *,
                           verified_band_hz=None, outside: str = 'refuse',
                           unverified=None, provenance=None) -> dict:
    """Shot-noise records of a synthetic population (M6) on the grid of
    synthesis.fft_grid(fs, N) and the band B of band_hz (synthesis rules):

        X_d,j = fs sum_c a_c F_c(omega_j) h_c,d(omega_j) sum_{n in c}
                sum_{p=0}^{K_n - 1} exp(-i omega_j tau_n,p)  (j in B),

    0 elsewhere, x = irfft(X, n=N); every pass superposed directly (not the
    geometric sum's closed form). H_band (C, |B|, D) finite. Pass times
    tau_n,p are formed in double before any phase: q = 0 t_n; 'plug' t_n +
    p*T_c; 'gamma' (t_n + p*L/u_c) + S_n,p, S_n,p the sequential sum of the
    bubble's first p loop transits. Summation: per class over the pass
    times flattened bubble by bubble, pass by pass, in chunks of
    max(1, synthesis._CHUNK//|B|) (numpy.exp(-1j*numpy.outer(omega,
    tau)).sum(axis=1) per chunk, chunk sums added in order); then the
    classes in order, fs*H_c*(a_c*F_c*A_c).

    Draw order (seed a numpy.random.SeedSequence or a nonnegative int; the
    synthesis._seed generator), per class in order: count_c =
    rng.poisson(nu_c T); t = rng.uniform(0.0, T, count_c); only when q > 0
    K = rng.geometric(1 - q, count_c); only when q > 0 and the loop law is
    'gamma' g = rng.gamma(n, loop_time_s/n, size=K.sum() - count_c),
    assigned bubble by bubble then pass by pass. T = N/fs. No detector
    noise is drawn. The expected CSD on B is synthetic_bubble_csd(H_band,
    pop, omega_band)'s S_y (no S_e; exact on the periodic FFT grid).

    Band, flags (verified_band_hz, outside, unverified: e.g. the OR of
    slab_synthetic_class_transfers' unverified on the band) and provenance
    as synthesis.synthesize_csd. Returns x, X, H, counts (C,),
    injection_times_s (C arrays), passes (C int arrays, all ones at q = 0),
    n_passes (C,), loop_transits_s (C arrays, or None per class when none is
    drawn), expected_csd (|B|, D, D), class_weights (C, |B|), the synthesis
    fields (bins, f_hz, omega_rad_s, fs_hz, N, df_hz, T_s, scale, flags,
    seed_record with this draw order, provenance), conventions (the
    module's), population (pop.describe()), draw_order, pass_times and
    summation (their definitions); everything checked finite."""
    pop = _check_population(pop)
    fs, N, f, bins, f_band, flags = synthesis._setup(
        fs, N, band_hz, verified_band_hz, outside, unverified, provenance)
    nb = bins.size
    H = _class_stack(H_band, pop.n_classes, nb, 'H_band')
    rng, seed_record = synthesis._seed(seed)
    seed_record = dict(seed_record, draw_order=dict(_SYNTHETIC_DRAW_ORDER))
    synthesis._refuse(flags, bins, f_band)
    T = N/fs
    q = pop.pass_survival_probability
    counts, times, passes, transits = [], [], [], []
    for c in range(pop.n_classes):
        count = int(rng.poisson(pop.nu_c[c]*T))
        t = rng.uniform(0.0, T, count)
        g = None
        if q > 0.0:
            K = rng.geometric(1.0 - q, count)
            if pop.loop_law == 'gamma':
                g = rng.gamma(pop.loop_stages, pop.loop_time_s/pop.loop_stages,
                              size=int(K.sum()) - count)
        else:
            K = np.ones(count, dtype=np.int64)
        counts.append(count)
        times.append(t)
        passes.append(np.asarray(K, dtype=np.int64))
        transits.append(g)
    omega = spectra.TWO_PI*f_band
    step = max(1, synthesis._CHUNK//max(nb, 1))
    Xb = np.zeros((nb, H.shape[2]), dtype=complex)
    for c in range(pop.n_classes):
        tau = _synthetic_pass_times(times[c], passes[c], transits[c], pop, c)
        A = np.zeros(nb, dtype=complex)
        for i in range(0, tau.size, step):
            A += np.exp(-1j*np.outer(omega, tau[i:i+step])).sum(axis=1)
        amp = pop.a_c[c]*_class_form(pop, c, omega)
        Xb += fs*H[c]*(amp*A)[:, None]
    X, x = synthesis._records(Xb, bins, N)
    csd = synthetic_bubble_csd(H, pop, omega)
    expected = csd['S_y']
    synthesis._finite_records(
        'synthetic_bubble_train', 'overflow in fs a_c F_c h_c sum exp(-i '
        'omega tau) or the inverse FFT, e.g. from a very large H_band',
        x=x, X=X, H=H, expected_csd=expected)
    out = synthesis._result(
        fs, N, band_hz, bins, f_band, flags, seed_record, provenance,
        kind='synthetic_bubble_train', x=x, X=X, H=H.copy(),
        n_channels=H.shape[2], counts=np.array(counts, dtype=np.int64),
        injection_times_s=times, passes=passes,
        n_passes=np.array([int(k.sum()) for k in passes], dtype=np.int64),
        loop_transits_s=transits, expected_csd=expected,
        class_weights=csd['class_weights'], largest_clipped_ratio=0.0,
        population=pop.describe(), draw_order=dict(_SYNTHETIC_DRAW_ORDER),
        pass_times=_SYNTHETIC_PASS_TIMES, summation=_SYNTHETIC_SUMMATION,
        synthetic=SYNTHETIC_NOTE, definition=_SYNTHETIC_RECORDS_DEFINITION)
    out['conventions'] = conventions()
    return out


def conventions() -> dict:
    """synthesis.conventions() (spectra's stored conventions, the grid,
    synthesis, factorization, draws, record variance, lag and estimator
    keys, the synthesize_modes draw order included) plus the continuum's
    compression, transported-option, loop-law, carrier-slip, mode,
    channel and PSD definitions, the standing localized sources' (P2a)
    source, spectrum, shape, hot-spot form, transfer, CSD and record
    definitions, the salt-carried plume's (P2b) transport law, factor
    and transfer, and the channel flow source's (P2c) model, weights,
    forcing, transfer and records, the flow source on the cylinder's (P2d)
    model, weights, forcing, transfer and records, and the labeled synthetic
    bubble
    stream's (P1s) population, slip, form, recirculation, CSD, record,
    pass-time, summation and draw definitions."""
    return dict(
        synthesis.conventions(),
        compression=('delta alpha_C(x, omega) = -alpha0 delta P(omega)/P0, '
                     'uniform in x (quasi-static pressure: acoustic transit '
                     'and the hydrostatic profile neglected); the rank-1 '
                     'factor of noise_field.propagating at u_p = math.inf'),
        transport=('delta alpha_T(x, omega) = alpha0 theta(omega) L(omega) '
                   'exp(-i omega x/u_g) with L(omega) = phi(omega)/(1 - r '
                   'phi(omega) exp(-i omega tau_c)), tau_c = L_core/u_g; '
                   'cell factor w(u_g); driver labeled "not supported by '
                   'the MSRE reports" (ORNL-TM-2315, p. 15)'),
        loop_laws=dict(
            gamma='phi(omega) = (1 + i omega tau_L/n)^(-n), computed as '
                  'exp(-n*log(1 + (1j*omega*tau_L)/n)) (log form, n >= 1 '
                  'integer stages)',
            plug='phi(omega) = exp(-i omega tau_L); refused with r = 1 '
                 '(poles on the real axis)'),
        carrier_speed=('u_g = S u with S = (1 - alpha0)/(slip_K - alpha0) '
                       '(ORNL-TM-2318, p. 7); slip_K = 1 gives S = 1 '
                       'exactly; tau_c = L_core/u_g'),
        psds=('S_P and S_theta: one-sided per-Hz nonnegative densities, a '
              'scalar (flat) or a callable of omega, in the caller\'s '
              'pressure unit squared per Hz (S_P) and 1/Hz (S_theta); '
              'only delta P/P0 enters the physics'),
        modes=('q = 0: delta P; q = 1: theta (when the transported option '
               'is on); the modes are independent, so their contributions '
               'add as powers, S = sum_q S_q,q k_q k_q^H + S_e,aug (never '
               'as amplitudes)'),
        channels=('channel 0 is the pressure delta P, unit pressure_unit; '
                  'channels 1..D are the detectors; the detector block of '
                  'S_aug is S_y; S_e,aug has a zero pressure row and '
                  'column (no noise on the pressure record)'),
        scaling=('both detector components are proportional to alpha0^2 at '
                 'fixed S_P/P0^2 and S_theta (a model property; the '
                 'reports\' NPSD proportional to V^2 does not by itself '
                 'discriminate compression from a bubble stream)'),
        localized_sources=('standing localized source p_q(x, omega) = '
                           'q(omega) s_q(x): one real scalar strength process '
                           'per source, coherent in space (rank 1); kinds '
                           f'{LOCALIZED_KINDS}'),
        localized_spectra=('one-sided per Hz in the source unit squared: a '
                           'nonnegative scalar (white); lorentzian_psd: '
                           'level/(1 + (omega tau)^2) (= spectra.lowpass_csd '
                           'at corner 1/(2 pi tau)); band_psd: level where '
                           'f_lo <= omega/(2 pi) <= f_hi (edges included), 0 '
                           'elsewhere; or any callable of omega'),
        localized_shapes=('window: overlap fraction of each cell; gaussian: '
                          'exp(-(x_c - x0)^2/(2 width^2)) at the cell centers; '
                          'explicit: the caller\'s real values; never '
                          'normalized (noise_sim shapes\' cell_values)'),
        hot_spot_forms=('per kelvin of salt temperature: production, one '
                        'relative fission term with coefficient alpha (1/K) on '
                        'every group with nu_sigma_f > 0; derivative, \'1/cm\' '
                        'absorption and fission terms with the per-group '
                        'derivatives as weights (or a '
                        'feedback.DerivativeChannels with zero graphite); '
                        'expansion, noise_field.void_terms scaled by beta_V '
                        '(a temperature rise acts as a void of fraction '
                        'beta_V dT); no delta D'),
        localized_transfer=('h_q(omega) = element_kernel(system, detectors, '
                            'terms_q, omega) @ s_q (D,); exact_route_checked '
                            'False at every omega: ' +
                            _LOCALIZED_EXACT_ROUTE_NOTE),
        localized_csd=('S_y = sum_q g_q g_q^H + S_e, g_q = sqrt(S_q) h_q; '
                       'independent sources, powers add (never amplitudes); '
                       'each term exactly Hermitian'),
        localized_records=('channels 0..Q-1 the source strengths (unit of '
                           'each source), Q..Q+D-1 the detectors; S_aug = '
                           'sum_q S_q k_q k_q^H + (0 (+) S_e), k_q = (e_q; '
                           'h_q); one synthesize_csd call, factor '
                           '\'cholesky\' by default (S_q > 0 and detector '
                           'noise > 0 at every band bin, refused otherwise), '
                           '\'eigh\' the opt-in'),
        plume=('salt-carried hot spot (P2b): ' + _PLUME_TRANSPORT_LAW),
        plume_factor=('w_k = (l_k/dx_k) exp(-kappa (alpha_k - x_s)) E1(kappa '
                      'l_k), E1(z) = (1 - exp(-z))/z (series where |z| < '
                      f'{PLUME_SERIES_RADIUS}), the exact cell average over '
                      'the part [alpha_k, beta_k] of cell k at or beyond x_s; '
                      '0.0 upstream; phase referenced to x_s'),
        plume_transfer=('h(omega) = element_kernel(terms_salt) @ w + a_g/(i '
                        'omega + a_g) element_kernel(terms_graphite) @ w; '
                        'exact_route_checked False at every omega: ' +
                        _PLUME_EXACT_ROUTE_NOTE + '; ' + PLUME_THERMAL_NOTE),
        flow_source=('blockage as a flow change in one channel (P2c, V9): ' +
                     _FLOW_MODEL + '; transport law: ' + _FLOW_TRANSPORT_LAW),
        flow_weights=('c_j per unit delta_u: 1 on the channel B; \'none\' 0 '
                      'elsewhere; \'conserved\' -A_B/A_R on the rest R, A_j = '
                      'grid.column_areas(), sum_j c_j A_j = 0; \'conserved\' '
                      'with R empty refused'),
        flow_forcing=_FLOW_FORCING_DEFINITION,
        flow_transfer=(_FLOW_TRANSFER_DEFINITION + '; x-z only; '
                       'advected_above_omega_res above '
                       'fv2d.advected_omega_res (reported, not refused); '
                       'exact_route_checked False at every omega: ' +
                       _FLOW_EXACT_ROUTE_NOTE),
        flow_records=('a FlowSource is accepted by localized_csd and '
                      'localized_records wherever a LocalizedSource is '
                      '(arithmetic unchanged); record channel \'q:<name>\', '
                      'unit \'cm/s\''),
        rz_flow_source=('flow source on the cylinder (P2d, V9 in r-z): ' +
                        _RZ_FLOW_MODEL),
        rz_flow_weights=_RZ_FLOW_WEIGHTS_DEFINITION,
        rz_flow_forcing=_RZ_FLOW_FORCING_DEFINITION,
        rz_flow_transfer=(_RZ_FLOW_TRANSFER_DEFINITION + '; r-z only; '
                          'advected_above_omega_res above '
                          'fv2d.advected_omega_res (reported, not refused); '
                          'exact_route_checked False at every omega: ' +
                          _RZ_FLOW_EXACT_ROUTE_NOTE),
        rz_flow_records=('a DiskFlowSource (and a ring FlowSource) is '
                         'accepted by localized_csd and localized_records '
                         'wherever a LocalizedSource is (arithmetic '
                         'unchanged); record channel \'q:<name>\', unit '
                         '\'cm/s\''),
        synthetic=SYNTHETIC_NOTE,
        synthetic_population=_SYNTHETIC_POPULATION_DEFINITION,
        synthetic_slip=_SYNTHETIC_SLIP_DEFINITION,
        synthetic_form=_SYNTHETIC_FORM_DEFINITION,
        synthetic_recirculation=_SYNTHETIC_RECIRCULATION_DEFINITION,
        synthetic_csd=_SYNTHETIC_CSD_DEFINITION,
        synthetic_records=_SYNTHETIC_RECORDS_DEFINITION,
        synthetic_pass_times=_SYNTHETIC_PASS_TIMES,
        synthetic_summation=_SYNTHETIC_SUMMATION,
        synthetic_draws=dict(_SYNTHETIC_DRAW_ORDER),
    )
