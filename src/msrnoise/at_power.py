"""The self-consistent at-power steady state of a flowing 1-D slab (card
TASK-20261111-01 P1): flux, precursors, node salt and graphite
temperatures and temperature-dependent cross sections solved together,
with the criticality control stated.

Model (card D1-D4; temperatures in K are differences from the reference
temperature at which the given isothermal, critical, uniform
``noise_sim`` system is defined):

* **Cross sections (D1).** In every cell i of thermal node j and every
  group g, for X in (sigma_a, nu_sigma_f)::

      X_g,i = X_ref,g + d_s,X,g T_j + d_g,X,g Gamma_j

  X_ref the system's (critical) values and d exactly
  ``feedback.channels.derivatives(system)`` (row 0 salt, row 1 graphite;
  the production form gives dnu_sigma_f = nu_sigma_f alpha, dsigma_a = 0).
  A negative sigma_a, a negative nu_sigma_f, or a cell whose group sum of
  nu_sigma_f is not positive raises ``ValueError``.
* **Control (D2).** nu_crit,g,i = nu_sigma_f,g,i / k_hot, k_hot the FV
  lambda-mode eigenvalue of the per-cell system (``surrogate.lambda_mode``;
  one common factor on every nu_sigma_f). ``control='k'``: the thermal
  model's power P0 given, k_hot found. ``control='power'``: ``k_target``
  and ``power_bracket_W`` given, P0 found by ``scipy.optimize.brentq`` on
  k_hot(P) - k_target (rtol 1e-13; a bracket without a sign change
  raises). The isothermal base is the same call at zero temperature,
  k_iso (exactly the ``time_domain.from_noise_system(...,
  base='fv_critical')`` call); the record gives k_hot/k_iso - 1.
* **Steady thermal field (D3; flowing systems only).** Node fission-power
  fraction p_j = sum_{i in N_j} sum_g nu_crit,g,i phi0_g,i dx_i (phi0 at
  unit production of the critical per-cell system). Salt: T_j = T_{j-1}
  + P0 p_j / Wc, T_{-1} = T_in (the node value is its outlet value, as in
  the upwind thermal rows of ``feedback``); graphite: Gamma_j = T_j +
  (1 - gamma) P0 p_j / (w_j hA). Inlet: open thermal inlet T_in =
  inlet_offset_K; loop T_in = rho T_out + inlet_offset_K, rho the real
  part of -feedback._thermal_loop_value(st, 0)/rates['flow'][0] (the
  steady loop return, today r_T), solved exactly for T_in given p:
  T_in = (rho P0 sum_j p_j / Wc + inlet_offset_K)/(1 - rho). rho >= 1
  with P0 > 0 (or with a nonzero offset), or hA = 0 with gamma < 1,
  raises naming the missing heat removal. hA = 0 with gamma = 1: no heat
  reaches the graphite, Gamma_j = T_j.
* **Iteration (D4).** Picard from T = Gamma = T_in of zero power on every
  node: each pass evaluates D1 at the current temperatures, solves the
  lambda mode, and updates (T_in, T, Gamma) by D3; it stops when the
  largest change of any node temperature (salt or graphite) is <= tol_K
  (default 1.0e-10 K); more than max_iter (default 200) passes raise
  "not converged" with the history. With P0 == 0.0 and inlet_offset_K ==
  0.0 (control 'k') there is one eigen solve and no iteration: the
  isothermal FV-critical state. The stored cross sections, k_hot, phi0,
  C0 and p_j are those of the last eigen solve; the stored temperatures
  are computed from that p_j (they differ from the temperatures at which
  the cross sections were evaluated by at most the last change).

The noise kernel linearized about the state (card P2, D4; ``kernel``,
``augmented_block``): the closed loop of ``feedback`` (D6 there) with
every piece taken from the state instead of the uniform reference system:

* the open-loop block A(omega) is ``flowing.coupled_block_arrays`` with
  the per-cell sigma_a,i and nu_crit,i of the state (the call
  ``flowing.coupled_block`` makes, on per-cell values);
* B_T theta = (dA/dtheta) x0 theta and the direct power term e are built
  from the state's phi0 and the channel derivatives d_X of D1, the
  nu_sigma_f derivative divided by k_hot (the control factor is held:
  dnu_crit = d_nf theta / k_hot); B_T carries prompt-only births on the
  neutron rows and beta_ih on the precursor rows
  (``perturbations.fission_forcing``), and -d_sa phi0 for absorption;
* the node power map is nu_crit,i dx_i / Pi0, Pi0 = sum_i sum_g
  nu_crit,g,i phi0_g,i dx_i (1 to roundoff: unit production);
* the thermal rows are ``feedback._thermal_matrix`` with the state's e and
  the rates of the thermal model at the state's power P0 (the solved one
  for control 'power');
* a relative mode amplitude (delta X / X) scales with the per-cell value
  of the state, sigma_a,g,i for absorption and nu_crit,g,i for fission (a
  weighted group with a zero per-cell value in some cell is refused);
  absolute and source terms, the detectors (y0 included) and the shapes
  see the reference system with phi0 replaced by the state's.

Routes 'augmented' (one splu of the augmented block per omega, every mode
refined once on the same factors; with decay heat refined by
decay_heat.refined_solve, double-double residual, card P4-fix1) and 'loop' (X_m = A^-1 b_m, X_T =
A^-1 B_T, dense S = T + P X_T) as ``feedback.kernel``; K_open is solved on
the state's own open-loop block. There is no zero short-circuit: with
every coefficient 0.0, B_T = 0 and the chosen route runs.

Decay heat (card P4, D5; ``feedback.FeedbackModel.decay_heat``, a
``msrnoise.decay_heat.DecayHeat``): the steady thermal field of D3 takes
the deposited node power, q_j = (1 - f_d) p_j + sum_k lambda_k int_{N_j}
h_k dx (the families' steady stored heat h_k of the state's fission-power
distribution, at every Picard pass), split by gamma and each family's
gamma_k: T_j = T_{j-1} + P0 q_j / Wc, Gamma_j = T_j + P0 q^g_j/(w_j hA),
so the salt carries out c P0 (c = sum_j q_j, the core-deposited
fraction); the loop-released and discharged heat are recorded, not
returned (card OQ-5). hA = 0 needs gamma = 1 and every gamma_k = 1. The
kernel about the state carries the families in its block (the family
production from the state's nu_crit and phi0, the direct terms
included); ``power`` stays the fission power, ``deposited_power`` is new.
A DecayHeat with every power_fraction exactly 0.0 takes the paths without
decay heat, bit for bit.

Density and void feedback (card TASK-20261211-02 DV4): a model holding
density_void.SaltExpansion or VoidChannels (alone or in a ChannelSet)
whose D or scatter law is nonzero (dD, dS = density_void.
expansion_derivatives(channels, system), the D2 law on the reference
values) extends D1 per cell: D_g,i = D_ref,g + dD_s,g T_j + dD_g,g
Gamma_j and scatter[:, :, i] = scatter_ref + dS_s T_j + dS_g Gamma_j
(the graphite rows are zero), sigma_a and nu_sigma_f as above; every
Picard pass solves surrogate.lambda_mode with the per-cell D and (G, G,
n) scatter and refine=1 (NRH 54); a non-positive D or a negative scatter
raises ValueError. The isothermal base k_iso and the zero-power,
zero-offset short-circuit are the unchanged calls. The state holds the
per-cell D and scatter (None otherwise: the reference values in every
cell). The kernel about the state takes the open block with that D and
scatter, and B_T gains on the neutron rows the leakage part -L'(D_i)
[dD_g 1_{N_j}] phi0_g (density_void.leakage_columns at the state's
per-cell D: the series-resistance form at every face, NRH 5) and the
removal part +dS[g, h] phi0_h on row h, -dS[g, h] phi0_h on row g; dD and
dS are not divided by k_hot (only the nu_sigma_f derivative is, NRH 52).
A density_void.PressureMode is accepted by kernel and augmented_block:
per unit dP/P0 its forcing is minus the one-node B_T column of
SaltExpansion(c_P/(1 - alpha0), shares) built the same way about the
state (reference-value derivatives, the nu_sigma_f part divided by
k_hot), and its direct power fraction (1/Pi0) sum_g dnu_sigma_f,g/k_hot
phi0_g,i dx_i enters the thermal rows as a fission mode's. Without a
nonzero D or scatter law and without a PressureMode every path is the
one above, bit for bit.
"""
from __future__ import annotations

import dataclasses
import os
import platform
from dataclasses import InitVar, dataclass

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import splu

from . import __version__ as _MSRNOISE_VERSION
from . import decay_heat as _dh
from . import density_void as _dv
from . import feedback as _fbm
from . import flowing, noise_sim, perturbations, spectra
from .surrogate import lambda_mode as _lambda_mode

CONTROLS = ('k', 'power')
POWER_RTOL = 1e-13          # D2: brentq relative tolerance of control='power'
DEFAULT_TOL_K = 1e-10       # D4
DEFAULT_MAX_ITER = 200      # D4
RECORD_KIND = 'msrnoise at-power steady state (card TASK-20261111-01 P1)'


# ---------------------------------------------------------------------------
# the state
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class AtPowerState:
    """The self-consistent at-power steady state (D1-D4).

    system: the reference (isothermal, critical, uniform) noise_sim system;
    feedback: the feedback model; control: 'k' or 'power'.
    sigma_a, nu_sigma_f (G, n): the per-cell cross sections of D1 (unscaled
    nu_sigma_f); nu_crit (G, n) = nu_sigma_f / k_hot. k_hot, k_iso: the FV
    lambda-mode eigenvalues at power and at zero temperature. phi0 (G, n),
    C0 (C, n): the critical per-cell system's state at unit production
    (sum_g int nu_crit phi0 dx = 1). salt_K, graphite_K (n_T,): node
    temperatures (K above the reference temperature); inlet_K: the inlet
    salt temperature; node_power_fraction (n_T,): p_j. power_W: P0 used
    (given for 'k', found for 'power'); k_target: 'power' only.
    history: the largest temperature change of each Picard pass (K);
    iterations = len(history) (0 for the isothermal short-circuit).
    partition: feedback's node partition (node_of_cell, edges_cm,
    weights, ...). record: JSON data (with decay heat its
    checks.salt_heat_out_over_P0_minus_1 reads c - 1, one less than the
    core-deposited fraction, because the salt carries out c P0; the salt
    balance with decay heat is
    decay_heat.salt_heat_out_over_deposited_minus_1).
    decay_heat_steady (card P4): with decay heat,
    decay_heat.steady of the stored state (deposited node
    fractions q, q_salt, q_graphite, core c, loop l, discharged d); None
    without. D (G, n), scatter (G, G, n) [to, from, cell] (card
    TASK-20261211-02 DV4; read-only properties from the init-only
    laws_cells, not dataclass fields): the per-cell diffusion coefficient
    and scatter of a model with a nonzero D or scatter law, solved by
    Picard; None otherwise (the reference medium's values in every cell).
    dataclasses.replace drops them (at_power.kernel then refuses a state
    with D or scatter laws and nonzero temperatures) unless they are passed
    on: dataclasses.replace(state, ..., laws_cells=(state.D,
    state.scatter))."""

    system: noise_sim.NoiseSystem
    feedback: _fbm.FeedbackModel
    control: str
    sigma_a: np.ndarray
    nu_sigma_f: np.ndarray
    nu_crit: np.ndarray
    k_hot: float
    k_iso: float
    phi0: np.ndarray
    C0: np.ndarray
    phi0_iso: np.ndarray
    salt_K: np.ndarray
    graphite_K: np.ndarray
    inlet_K: float
    node_power_fraction: np.ndarray
    power_W: float
    k_target: float | None
    inlet_offset_K: float
    loop_return: float
    history: tuple
    partition: dict
    record: dict
    decay_heat_steady: dict | None = None
    # card TASK-20261211-02 DV4: (D, scatter) of the Picard state, an init-only
    # value (not a dataclass field, so the field set stays the one before DV4)
    laws_cells: InitVar[tuple | None] = None

    def __post_init__(self, laws_cells):
        object.__setattr__(self, '_laws_cells', laws_cells)

    @property
    def D(self) -> np.ndarray | None:
        """(G, n) per-cell D of a state with a nonzero D or scatter law (card
        TASK-20261211-02 DV4); None otherwise, and None on a state copied
        by dataclasses.replace(state, ...), unless it is passed on as
        dataclasses.replace(state, ..., laws_cells=(state.D, state.scatter))."""
        lc = self.__dict__.get('_laws_cells')
        return None if lc is None else lc[0]

    @property
    def scatter(self) -> np.ndarray | None:
        """(G, G, n) per-cell scatter[to, from, cell] of a state with a
        nonzero D or scatter law (card TASK-20261211-02 DV4); None
        otherwise, and None on a state copied by dataclasses.replace(state,
        ...), unless it is passed on as dataclasses.replace(state, ...,
        laws_cells=(state.D, state.scatter))."""
        lc = self.__dict__.get('_laws_cells')
        return None if lc is None else lc[1]

    @property
    def iterations(self) -> int:
        return len(self.history)

    @property
    def outlet_K(self) -> float:
        return float(self.salt_K[-1])

    @property
    def n_nodes(self) -> int:
        return int(self.salt_K.size)


# ---------------------------------------------------------------------------
# input checks
# ---------------------------------------------------------------------------

def _finite(value, name: str) -> float:
    return _fbm._real(value, name)


def _max_iter(value) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'max_iter must be an integer >= 1, got {value!r}')
    if int(value) < 1:
        raise ValueError(f'max_iter must be an integer >= 1, got {value!r}')
    return int(value)


def _bracket(value) -> tuple[float, float]:
    try:
        lo, hi = value
    except (TypeError, ValueError):
        raise ValueError('power_bracket_W must be a pair (P_lo, P_hi) in W, '
                         f'got {value!r}') from None
    lo = _finite(lo, 'power_bracket_W[0]')
    hi = _finite(hi, 'power_bracket_W[1]')
    if not 0.0 <= lo < hi:
        raise ValueError(f'power_bracket_W must satisfy 0 <= P_lo < P_hi, got ({lo!r}, {hi!r})')
    return lo, hi


# ---------------------------------------------------------------------------
# pieces
# ---------------------------------------------------------------------------

def _per_cell_groups(value, G: int, n: int):
    """A per-group coefficient as (G, n) when the group count equals the
    cell count (G = n >= 2): a 1-D length-n array is then ambiguous to
    surrogate.lambda_mode's per-cell layout and raises NRH 8's ValueError,
    so it is repeated over the cells here. Otherwise (G != n, 2-D, scalar)
    the value is passed as given, which leaves those calls bit for bit
    unchanged."""
    a = np.asarray(value, dtype=float)
    if a.ndim == 1 and a.size == G and G == n and n > 1:
        return np.repeat(a[:, None], n, axis=1)
    return value


def _eigen(system, p: dict, sigma_a, nu_sigma_f, *, D=None, scatter=None, refine: int = 0):
    """The FV lambda mode of the system's geometry with the given sigma_a
    and nu_sigma_f (per group (G,) or per cell (G, n)); every other
    argument exactly as time_domain's fv_critical base. The medium's D, v
    and both coefficients are passed per cell ({G, n}) when G = n >= 2
    (``_per_cell_groups``), the layout lambda_mode reads unambiguously.
    Card TASK-20261211-02 DV4: D (G, n) and scatter (G, G, n) per cell
    replace the medium's when given (scatter all zero: none), and refine is
    lambda_mode's (NRH 54); without them the call is the one above."""
    n = system.n
    G = int(p['G'])
    if D is None and scatter is None and refine == 0:
        return _lambda_mode(system.mesh,
                            _per_cell_groups(p['D'], G, n),
                            _per_cell_groups(p['v'], G, n),
                            _per_cell_groups(sigma_a, G, n),
                            _per_cell_groups(nu_sigma_f, G, n),
                            list(system.precursors), u=p['u'],
                            scatter=(p['scatter'] if np.any(p['scatter']) else None),
                            chi_prompt=p['chi_prompt'], groups=G,
                            left=system.faces[0], right=system.faces[1],
                            loop_time_s=system.loop_time_s,
                            return_fraction=(system.return_fraction
                                             if system.loop_time_s is not None else 1.0))
    Dc = _per_cell_groups(p['D'], G, n) if D is None else D
    sc = p['scatter'] if scatter is None else scatter
    return _lambda_mode(system.mesh, Dc,
                        _per_cell_groups(p['v'], G, n),
                        _per_cell_groups(sigma_a, G, n),
                        _per_cell_groups(nu_sigma_f, G, n),
                        list(system.precursors), u=p['u'],
                        scatter=(sc if np.any(sc) else None),
                        chi_prompt=p['chi_prompt'], groups=G,
                        left=system.faces[0], right=system.faces[1],
                        loop_time_s=system.loop_time_s,
                        return_fraction=(system.return_fraction
                                         if system.loop_time_s is not None else 1.0),
                        refine=refine)


LAWS_REFINE = 1             # card TASK-20261211-02 DV4: lambda_mode refine (NRH 54)
LAWS_DEFINITION = (
    'card TASK-20261211-02 DV4: D_g,i = D_ref,g + dD_s,g T_j + dD_g,g Gamma_j, scatter[:, :, i] = '
    'scatter_ref + dS_s T_j + dS_g Gamma_j (dD, dS = density_void.expansion_derivatives on the '
    'reference values; graphite rows zero); every Picard pass is surrogate.lambda_mode with the '
    'per-cell D and scatter and refine=1 (NRH 54); k_iso and the zero-power short-circuit '
    'unchanged')


def _laws(channels, system):
    """(dD (2, G), dS (2, G, G)) of the model's D and scatter laws (card
    TASK-20261211-02 DV4; density_void.expansion_derivatives), or None
    when the model has none or both are exactly zero (the unchanged
    paths)."""
    exp = _dv.expansion_derivatives(channels, system)
    if exp is None:
        return None
    dD = np.asarray(exp[0], dtype=float)
    dS = np.asarray(exp[1], dtype=float)
    if not (np.any(dD != 0) or np.any(dS != 0)):
        return None
    return dD, dS


def _scatter_cells(ref: np.ndarray, d: np.ndarray, T: np.ndarray, Gm: np.ndarray,
                   node: np.ndarray) -> np.ndarray:
    """DV4: (G, G, n) per-cell scatter[to, from, cell], scatter_ref + dS_s T_j
    + dS_g Gamma_j."""
    per_node = (ref[:, :, None]+d[0][:, :, None]*T[None, None, :]
                + d[1][:, :, None]*Gm[None, None, :])
    return np.ascontiguousarray(per_node[:, :, node])


def _check_laws(D: np.ndarray, S: np.ndarray, node: np.ndarray, T: np.ndarray,
                Gm: np.ndarray) -> None:
    if not (np.all(np.isfinite(D)) and np.all(np.isfinite(S))):
        raise ValueError('at_power: the D and scatter laws (card TASK-20261211-02 DV4) are not '
                         'finite at the node temperatures')
    if np.any(D <= 0):
        g, i = np.argwhere(D <= 0)[0]
        j = int(node[i])
        raise ValueError(f'at_power: non-positive D = {D[g, i]!r} in group {g}, node {j} '
                         f'(T = {T[j]!r} K, Gamma = {Gm[j]!r} K): the D law (card '
                         'TASK-20261211-02 DV4) leaves its range')
    if np.any(S < 0):
        g, h, i = np.argwhere(S < 0)[0]
        j = int(node[i])
        raise ValueError(f'at_power: negative scatter[{g}, {h}] = {S[g, h, i]!r} in node {j} '
                         f'(T = {T[j]!r} K, Gamma = {Gm[j]!r} K): the scatter law (card '
                         'TASK-20261211-02 DV4) leaves its range')


def _cross_sections(ref: np.ndarray, d: np.ndarray, T: np.ndarray, Gm: np.ndarray,
                    node: np.ndarray) -> np.ndarray:
    """D1: (G, n) per-cell values, X_ref + d_s T_j + d_g Gamma_j."""
    per_node = ref[:, None]+d[0][:, None]*T[None, :]+d[1][:, None]*Gm[None, :]
    return np.ascontiguousarray(per_node[:, node])


def _check_cross_sections(sa: np.ndarray, nf: np.ndarray, node: np.ndarray,
                          T: np.ndarray, Gm: np.ndarray) -> None:
    if not (np.all(np.isfinite(sa)) and np.all(np.isfinite(nf))):
        raise ValueError('at_power: the D1 cross sections are not finite at the node '
                         'temperatures')
    if np.any(sa < 0):
        g, i = np.argwhere(sa < 0)[0]
        j = int(node[i])
        raise ValueError(f'at_power: negative sigma_a = {sa[g, i]!r} in group {g}, node {j} '
                         f'(T = {T[j]!r} K, Gamma = {Gm[j]!r} K): the D1 cross-section law '
                         'leaves its range')
    if np.any(nf < 0):
        g, i = np.argwhere(nf < 0)[0]
        j = int(node[i])
        raise ValueError(f'at_power: negative nu_sigma_f = {nf[g, i]!r} in group {g}, node '
                         f'{j} (T = {T[j]!r} K, Gamma = {Gm[j]!r} K): the D1 production '
                         'leaves its range')
    tot = nf.sum(axis=0)
    if np.any(tot <= 0):
        i = int(np.flatnonzero(tot <= 0)[0])
        j = int(node[i])
        raise ValueError(f'at_power: non-positive production, sum_g nu_sigma_f = {tot[i]!r} '
                         f'in node {j} (T = {T[j]!r} K, Gamma = {Gm[j]!r} K): the D1 '
                         'production leaves its range')


def _node_power(nu_crit: np.ndarray, phi0: np.ndarray, dx: np.ndarray, node: np.ndarray,
                nT: int) -> np.ndarray:
    prod = (nu_crit*phi0*dx[None, :]).sum(axis=0)
    return _fbm._node_sum(node, nT, prod)


def _thermal_field(P0: float, p: np.ndarray, *, rho: float, offset: float, Wc: float,
                   w: np.ndarray, hA: float, gam: float):
    """D3: (T_in, T (n_T,), Gamma (n_T,)) for node power fractions p."""
    t_in = (rho*P0*float(p.sum())/Wc+offset)/(1.0-rho)
    T = t_in+np.cumsum(P0*p/Wc)
    if hA > 0:
        Gm = T+(1.0-gam)*P0*p/(w*hA)
    else:                       # gamma == 1 (checked): no heat reaches the graphite
        Gm = T.copy()
    return t_in, T, Gm


def _thermal_field_dh(P0: float, q: np.ndarray, qg: np.ndarray, *, rho: float, offset: float,
                      Wc: float, w: np.ndarray, hA: float):
    """D3 with decay heat (card P4): (T_in, T, Gamma) for the deposited node
    fractions q (total) and qg (graphite part)."""
    t_in = (rho*P0*float(q.sum())/Wc+offset)/(1.0-rho)
    T = t_in+np.cumsum(P0*q/Wc)
    if hA > 0:
        Gm = T+P0*qg/(w*hA)
    else:                       # gamma == 1 and every gamma_k == 1 (checked)
        Gm = T.copy()
    return t_in, T, Gm


def _picard(system, p: dict, st: dict, d_sa, d_nf, P0: float, offset: float, rho: float,
            tol: float, max_iter: int, laws=None):
    th = st['feedback'].thermal
    dh = st['feedback'].decay_heat
    dh_on = dh is not None and not dh.is_zero
    part = st['partition']
    node, nT, w = part['node_of_cell'], part['n_nodes'], part['weights']
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    Wc, hA, gam = st['Wc'], th.conductance_W_per_K, th.salt_power_fraction
    sa_ref = system.group_values('sigma_a')
    nf_ref = system.group_values('nu_sigma_f')
    t0 = offset/(1.0-rho)
    T = np.full(nT, t0)
    Gm = np.full(nT, t0)
    history = []
    for _ in range(max_iter):
        sa = _cross_sections(sa_ref, d_sa, T, Gm, node)
        nf = _cross_sections(nf_ref, d_nf, T, Gm, node)
        _check_cross_sections(sa, nf, node, T, Gm)
        if laws is None:
            Dc = Sc = None
            eig = _eigen(system, p, sa, nf)
        else:                           # card TASK-20261211-02 DV4: D and scatter laws
            Dc = _cross_sections(p['D'], laws[0], T, Gm, node)
            Sc = _scatter_cells(p['scatter'], laws[1], T, Gm, node)
            _check_laws(Dc, Sc, node, T, Gm)
            eig = _eigen(system, p, sa, nf, D=Dc, scatter=Sc, refine=LAWS_REFINE)
        k = float(eig.k)
        nu_crit = nf/k
        phi0 = np.array(eig.phi0, dtype=float, copy=True)
        pj = _node_power(nu_crit, phi0, dx, node, nT)
        if dh_on:
            dst = _dh.steady(system, dh, (nu_crit*phi0*dx[None, :]).sum(axis=0), node, nT, gam)
            t_in, Tn, Gn = _thermal_field_dh(P0, dst['q'], dst['q_graphite'], rho=rho,
                                             offset=offset, Wc=Wc, w=w, hA=hA)
        else:
            dst = None
            t_in, Tn, Gn = _thermal_field(P0, pj, rho=rho, offset=offset, Wc=Wc, w=w, hA=hA,
                                          gam=gam)
        change = float(max(np.abs(Tn-T).max(), np.abs(Gn-Gm).max()))
        history.append(change)
        T, Gm = Tn, Gn
        if change <= tol:
            out = dict(sigma_a=sa, nu_sigma_f=nf, nu_crit=nu_crit, k=k, phi0=phi0,
                       C0=np.array(eig.C0, dtype=float, copy=True), p=pj, inlet=t_in,
                       T=T, G=Gm, history=tuple(history), decay=dst)
            if laws is not None:
                out.update(D=Dc, scatter=Sc)
            return out
    raise ValueError(f'at_power: the Picard iteration is not converged after {max_iter} '
                     f'passes at P0 = {P0!r} W (tol_K = {tol!r} K); largest temperature '
                     f'change per pass (K): {[float(h) for h in history]}')


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------

def solve(system, feedback, *, control: str = 'k', k_target=None, power_bracket_W=None,
          inlet_offset_K=0.0, tol_K=DEFAULT_TOL_K, max_iter=DEFAULT_MAX_ITER) -> AtPowerState:
    """The self-consistent at-power steady state (D1-D4) of a flowing
    noise_sim system under a feedback.FeedbackModel.

    control: 'k' (P0 = feedback.thermal.power_W, k_hot found) or 'power'
    (k_target and power_bracket_W = (P_lo, P_hi) in W given, P0 found by
    brentq on k_hot(P) - k_target, rtol 1e-13; the thermal model's power_W
    is then unused). inlet_offset_K: the steady inlet offset (K; added to
    the loop return, or the inlet itself on an open inlet). tol_K: the
    Picard stop on the largest node-temperature change (K); max_iter: the
    largest number of passes.

    ValueError (each naming its cause): a system that is not a flowing
    noise_sim system; a model that is not a FeedbackModel; a thermal model
    with a separate heat transport (heat_speed_cm_s, heat_loop_time_s;
    card TASK-20261027-03 P7, D13; at_power.kernel refuses it too); an
    unknown control; control 'power' without k_target or power_bracket_W, or
    either given with control 'k'; non-finite inputs; tol_K <= 0; max_iter
    not an integer >= 1; a steady loop return rho >= 1 at power (or with a
    nonzero offset): no heat leaves; hA = 0 with gamma < 1: no heat leaves
    the graphite; a negative sigma_a, negative nu_sigma_f or non-positive
    production from D1; no convergence; a bracket without a sign change;
    and every refusal of surrogate.lambda_mode."""
    noise_sim.refuse_cell_system(system, 'at_power.solve')
    if not isinstance(system, noise_sim.NoiseSystem):
        raise ValueError('system must be a msrnoise.noise_sim.NoiseSystem')
    if not isinstance(feedback, _fbm.FeedbackModel):
        raise ValueError('feedback must be a msrnoise.feedback.FeedbackModel')
    _refuse_heat_transport(feedback)
    if system.kind != 'flowing':
        raise ValueError('at_power: a stagnant system is refused: the steady thermal field '
                         '(D3) needs the salt flow to remove the heat (flowing systems only)')
    if not isinstance(control, str) or control not in CONTROLS:
        raise ValueError(f'control must be one of {CONTROLS}, got {control!r}')
    offset = _finite(inlet_offset_K, 'inlet_offset_K')
    tol = _finite(tol_K, 'tol_K')
    if not tol > 0:
        raise ValueError(f'tol_K must be > 0, got {tol_K!r}')
    n_iter = _max_iter(max_iter)
    if control == 'k':
        if k_target is not None or power_bracket_W is not None:
            raise ValueError("k_target and power_bracket_W are for control='power' "
                             "(control='k' takes the thermal model's power_W)")
        kt = None
        bracket = None
    else:
        if k_target is None:
            raise ValueError("control='power' needs k_target (the k_hot to reach)")
        if power_bracket_W is None:
            raise ValueError("control='power' needs power_bracket_W = (P_lo, P_hi) in W")
        kt = _finite(k_target, 'k_target')
        if not kt > 0:
            raise ValueError(f'k_target must be > 0, got {k_target!r}')
        bracket = _bracket(power_bracket_W)
    st = _fbm._setup(system, feedback)
    th = feedback.thermal
    hA, gam = th.conductance_W_per_K, th.salt_power_fraction
    # D3: rho = Re(-loop value / flow rate), the rate real: the real part is
    # divided in real arithmetic (a complex division by the real rate rounds
    # r_T = 1 to 1 - 2^-53 and would pass the refusal below)
    rho = (float(np.real(-_fbm._thermal_loop_value(st, 0.0)))/float(st['rates']['flow'][0])
           if st['loop'] else 0.0)
    P_given = th.power_W if control == 'k' else None
    if rho >= 1.0 and (control == 'power' or P_given > 0 or offset != 0.0):
        raise ValueError(f'at_power: the steady loop return rho = {rho!r} >= 1 returns every '
                         'temperature deviation: no heat leaves the loop, no steady state '
                         'at power or with an inlet offset (an open inlet or a return '
                         'below 1 removes the heat)')
    if hA == 0.0 and gam < 1.0:
        raise ValueError(f'at_power: conductance_W_per_K hA = 0 with salt_power_fraction '
                         f'gamma = {gam!r} < 1: the graphite receives heat and has no heat '
                         'removal, no steady state')
    dh = feedback.decay_heat
    dh_on = dh is not None and not dh.is_zero
    if dh_on and hA == 0.0:
        low = [f.name for f in dh.families
               if f.salt_power_fraction is not None and f.salt_power_fraction < 1.0]
        if low:
            raise ValueError(f'at_power: conductance_W_per_K hA = 0 with decay-heat families '
                             f'{low} depositing in the graphite (salt_power_fraction < 1): the '
                             'graphite has no heat removal, no steady state')
    p = flowing._group_arrays(system.medium)
    d_sa, d_nf = feedback.channels.derivatives(system)
    d_sa = np.asarray(d_sa, dtype=float)
    d_nf = np.asarray(d_nf, dtype=float)
    laws = _laws(feedback.channels, system)     # card TASK-20261211-02 DV4; None: unchanged
    iso = _eigen(system, p, p['sigma_a'], p['nu_sigma_f'])
    k_iso = float(iso.k)
    part = st['partition']
    nT, node = part['n_nodes'], part['node_of_cell']
    G, n = system.G, system.n
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    phi_iso = np.array(iso.phi0, dtype=float, copy=True)

    def run(P0: float) -> dict:
        if laws is None:
            return _picard(system, p, st, d_sa, d_nf, P0, offset, rho, tol, n_iter)
        return _picard(system, p, st, d_sa, d_nf, P0, offset, rho, tol, n_iter, laws=laws)

    search = None
    if control == 'k' and P_given == 0.0 and offset == 0.0:
        # D4: the isothermal FV-critical state, one eigen solve, no iteration
        sa = np.repeat(p['sigma_a'][:, None], n, axis=1)
        nf = np.repeat(p['nu_sigma_f'][:, None], n, axis=1)
        nu_crit = np.repeat((np.asarray(p['nu_sigma_f'], dtype=float)/k_iso)[:, None], n,
                            axis=1)
        sol = dict(sigma_a=sa, nu_sigma_f=nf, nu_crit=nu_crit, k=k_iso, phi0=phi_iso.copy(),
                   C0=np.array(iso.C0, dtype=float, copy=True),
                   p=_node_power(nu_crit, phi_iso, dx, node, nT), inlet=0.0,
                   T=np.zeros(nT), G=np.zeros(nT), history=(),
                   decay=(_dh.steady(system, dh, (nu_crit*phi_iso*dx[None, :]).sum(axis=0),
                                     node, nT, gam) if dh_on else None))
        P0 = 0.0
    elif control == 'k':
        P0 = float(P_given)
        sol = run(P0)
    else:
        cache = {}

        def f(P):
            P = float(P)
            if P not in cache:
                cache[P] = run(P)
            return cache[P]['k']-kt
        lo, hi = bracket
        f_lo, f_hi = f(lo), f(hi)
        if not (np.sign(f_lo)*np.sign(f_hi) <= 0):
            raise ValueError(f'at_power: power_bracket_W = ({lo!r}, {hi!r}) W has no sign '
                             f'change of k_hot(P) - k_target (k_target = {kt!r}): '
                             f'{f_lo!r} and {f_hi!r}')
        if f_lo == 0.0:
            P0 = lo
        elif f_hi == 0.0:
            P0 = hi
        else:
            P0, res = brentq(f, lo, hi, rtol=POWER_RTOL, full_output=True)
            P0 = float(P0)
            search = dict(iterations=int(res.iterations), function_calls=int(res.function_calls),
                          converged=bool(res.converged))
        f(P0)
        sol = cache[P0]
        search = dict(search or {}, bracket_W=[lo, hi], k_minus_target_at_bracket=[f_lo, f_hi],
                      k_minus_target_at_root=sol['k']-kt, rtol=POWER_RTOL)
    for key in ('sigma_a', 'nu_sigma_f', 'nu_crit', 'phi0', 'C0', 'p', 'T', 'G'):
        sol[key] = np.array(sol[key], dtype=float, copy=True)
        sol[key].setflags(write=False)
    laws_state = {}
    if 'D' in sol:                      # card TASK-20261211-02 DV4: the Picard D and scatter
        pair = []
        for key in ('D', 'scatter'):
            a = np.array(sol[key], dtype=float, copy=True)
            a.setflags(write=False)
            pair.append(a)
        laws_state['laws_cells'] = tuple(pair)
    phi_iso.setflags(write=False)
    record = _record(system, feedback, control, sol, k_iso, phi_iso, P0, kt, offset, rho,
                     tol, n_iter, part, st, dx, search)
    part_out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                for k, v in part.items()}
    dsteady = sol.get('decay')
    if dsteady is not None:
        for key in ('q', 'q_salt', 'q_graphite', 'prompt'):
            dsteady[key] = np.array(dsteady[key], dtype=float, copy=True)
            dsteady[key].setflags(write=False)
    return AtPowerState(system=system, feedback=feedback, control=control,
                        sigma_a=sol['sigma_a'], nu_sigma_f=sol['nu_sigma_f'],
                        nu_crit=sol['nu_crit'], k_hot=float(sol['k']), k_iso=k_iso,
                        phi0=sol['phi0'], C0=sol['C0'], phi0_iso=phi_iso,
                        salt_K=sol['T'], graphite_K=sol['G'], inlet_K=float(sol['inlet']),
                        node_power_fraction=sol['p'], power_W=float(P0), k_target=kt,
                        inlet_offset_K=offset, loop_return=rho, history=sol['history'],
                        partition=part_out, record=record, decay_heat_steady=dsteady,
                        **laws_state)


def _record(system, feedback, control, sol, k_iso, phi_iso, P0, kt, offset, rho, tol,
            n_iter, part, st, dx, search) -> dict:
    th = feedback.thermal
    Wc, hA, gam = st['Wc'], th.conductance_W_per_K, th.salt_power_fraction
    p, T, Gm, w = sol['p'], sol['T'], sol['G'], part['weights']
    t_in = float(sol['inlet'])
    phi = sol['phi0']
    # flux change against the isothermal state (both at unit production of
    # their own critical systems): over the largest, and pointwise after
    # matching phi's production under the isothermal critical nu_sigma_f
    nu_iso = system.group_values('nu_sigma_f')[:, None]/k_iso
    scale = float((nu_iso*phi_iso*dx).sum()/(nu_iso*phi*dx).sum())
    heat_out = Wc*(float(T[-1])-t_in)
    dst = sol.get('decay')
    if dst is None:
        graphite_in = (1.0-gam)*P0*p
        graphite_bal = (float(np.abs(w*hA*(Gm-T)-graphite_in).max()/np.abs(graphite_in).max())
                        if P0 > 0 and gam < 1 else None)
    else:
        graphite_in = P0*np.asarray(dst['q_graphite'], dtype=float)
        graphite_bal = (float(np.abs(w*hA*(Gm-T)-graphite_in).max()/np.abs(graphite_in).max())
                        if P0 > 0 and np.abs(graphite_in).max() > 0 else None)
    out = {
        'kind': RECORD_KIND,
        'msrnoise_version': _MSRNOISE_VERSION,
        'control': control,
        'definitions': dict(
            cross_sections='D1: X_g,i = X_ref,g + d_s,X,g T_j + d_g,X,g Gamma_j, X in '
                           '(sigma_a, nu_sigma_f), d = channels.derivatives(system)',
            control='D2: nu_crit = nu_sigma_f / k_hot, k_hot the FV lambda-mode eigenvalue '
                    '(surrogate.lambda_mode) of the per-cell system',
            thermal='D3: p_j = sum_{i in N_j} sum_g nu_crit phi0 dx (unit production); '
                    'T_j = T_{j-1} + P0 p_j / Wc, T_{-1} = T_in; Gamma_j = T_j + '
                    '(1 - gamma) P0 p_j / (w_j hA); T_in = rho T_out + inlet_offset_K',
            iteration='D4: Picard from T = Gamma = T_in of zero power; stop at the largest '
                      'node-temperature change <= tol_K; cross sections, k_hot, phi0 and p '
                      'of the last eigen solve, temperatures from that p',
            temperatures='K above the reference temperature of the given isothermal system'),
        'system': dict(name=system.name, n_cells=int(system.n), groups=int(system.G),
                       families=int(system.C), length_cm=float(system.mesh.length),
                       u_cm_s=float(system.u), faces=list(system.faces),
                       loop_time_s=system.loop_time_s,
                       return_fraction=float(system.return_fraction)),
        'feedback': feedback.describe(),
        'power_W': float(P0),
        'k_target': kt,
        'power_search': search,
        'inlet_offset_K': float(offset),
        'loop_return_rho': float(rho),
        'tol_K': float(tol),
        'max_iter': int(n_iter),
        'iterations': len(sol['history']),
        'history_K': [float(h) for h in sol['history']],
        'k_hot': float(sol['k']),
        'k_iso': float(k_iso),
        'k_hot_over_k_iso_minus_1': float(sol['k'])/float(k_iso)-1.0,
        'nodes': dict(n_nodes=int(part['n_nodes']), edges_cm=part['edges_cm'].tolist(),
                      weights=part['weights'].tolist()),
        'inlet_K': t_in,
        'outlet_K': float(T[-1]),
        'salt_K': T.tolist(),
        'graphite_K': Gm.tolist(),
        'node_power_fraction': p.tolist(),
        'checks': dict(
            sum_p_minus_1=float(p.sum())-1.0,
            salt_heat_out_over_P0_minus_1=(heat_out/P0-1.0 if P0 > 0 else None),
            graphite_balance_rel=graphite_bal,
            last_change_K=(float(sol['history'][-1]) if sol['history'] else None)),
        'flux_change_over_max': float(np.abs(phi-phi_iso).max()/np.abs(phi_iso).max()),
        'flux_change_pointwise': float(np.abs(phi*scale/phi_iso-1.0).max()),
        'environment': dict(python=platform.python_version(), numpy=np.__version__,
                            scipy=scipy.__version__, machine=platform.machine(),
                            threads={k: os.environ.get(k) for k in _fbm.THREAD_VARS}),
    }
    if 'D' in sol:                      # card TASK-20261211-02 DV4; no key otherwise
        out['definitions']['D_scatter'] = LAWS_DEFINITION
        Dc, Sc = np.asarray(sol['D']), np.asarray(sol['scatter'])
        out['D_scatter'] = dict(refine=LAWS_REFINE, D_min_cm=Dc.min(axis=1).tolist(),
                                D_max_cm=Dc.max(axis=1).tolist(),
                                scatter_min_per_cm=Sc.min(axis=2).tolist(),
                                scatter_max_per_cm=Sc.max(axis=2).tolist())
    dh = feedback.decay_heat
    if dh is not None:                  # no key without decay heat: records unchanged
        if dst is None:
            out['decay_heat'] = _dh.zero_record(dh)
        else:
            c = float(dst['core'])
            out['decay_heat'] = dict(
                used=True, steady=_dh.steady_record(dst), deposited_W=c*float(P0),
                loop_released_W=float(dst['loop'])*float(P0),
                discharged_W=float(dst['discharged'])*float(P0),
                thermal='D3 with decay heat: T_j = T_{j-1} + P0 q_j/Wc, Gamma_j = T_j + '
                        'P0 q^g_j/(w_j hA), q_j the deposited node fraction',
                salt_heat_out_over_deposited_minus_1=(heat_out/(c*float(P0))-1.0
                                                      if P0 > 0 else None))
    return out


# ---------------------------------------------------------------------------
# the noise kernel linearized about the state (card P2, D4)
# ---------------------------------------------------------------------------

ROUTES = _fbm.ROUTES
KERNEL_KIND = 'msrnoise.at_power.kernel'
BLOCK_KIND = 'msrnoise.at_power.augmented_block'
LINEARIZATION = ('D4: the closed loop of feedback (D6) about the at-power state: A(omega) = '
                 'flowing.coupled_block_arrays with the per-cell sigma_a,i and nu_crit,i; B_T '
                 'and the direct power term e from the state phi0 and the channel derivatives '
                 'd_X (the nu_sigma_f derivative divided by k_hot, the control factor held); '
                 'power map nu_crit,i dx_i/Pi0; thermal rows at the state power P0; a relative '
                 'mode amplitude scaled by the per-cell critical cross section')
OPEN_LOOP_BLOCK = ('flowing.coupled_block_arrays on the state per-cell sigma_a and nu_crit '
                   '(the coupled_block call on per-cell values)')




def _check_state(state) -> None:
    if not isinstance(state, AtPowerState):
        raise ValueError('state must be a msrnoise.at_power.AtPowerState (from at_power.solve), '
                         f'got {type(state).__name__}')


def _refuse_heat_transport(feedback) -> None:
    """Card TASK-20261027-03 P7, D13: a thermal model with a separate heat
    transport (heat_speed_cm_s, heat_loop_time_s) is refused. (Card
    TASK-20261211-02 DV1-DV3 refused salt expansion and void feedback here
    until DV4, which builds their at-power state.)"""
    if feedback.thermal.separate_heat_transport:
        raise ValueError('at_power refuses a feedback model with a separate heat transport '
                         '(ThermalModel heat_speed_cm_s, heat_loop_time_s): the at-power state '
                         'and its kernel take the salt temperature at the system speed and '
                         'loop (card TASK-20261027-03 P7, D13)')


def _kernel_setup(state: AtPowerState) -> dict:
    """The omega-independent parts of the closed loop about the state (D4):
    feedback._setup's partition, rates, loop and plant for the thermal
    model at the state's power, with the power map, the direct term e, B_T
    and the coupling rows rebuilt from the state."""
    _refuse_heat_transport(state.feedback)
    system = state.system
    th = state.feedback.thermal
    if th.power_W != state.power_W:
        th = dataclasses.replace(th, power_W=float(state.power_W))
    model = _fbm.FeedbackModel(th, state.feedback.channels,
                               decay_heat=state.feedback.decay_heat)
    st = _fbm._setup(system, model)
    sysk = dataclasses.replace(system, phi0=state.phi0)
    part = st['partition']
    nT, node = part['n_nodes'], part['node_of_cell']
    G, n, C, N = st['G'], st['n'], st['C'], st['N']
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    phi0 = np.asarray(state.phi0, dtype=float)
    nu_crit = np.asarray(state.nu_crit, dtype=float)
    k_hot = float(state.k_hot)
    prod_cells = (nu_crit*phi0*dx[None, :]).sum(axis=0)              # (n,)
    Pi0 = float(prod_cells.sum())
    if not Pi0 > 0:
        raise ValueError(f'at_power: the state production Pi0 = {Pi0!r} is not positive')
    dsa, dnf = model.channels.derivatives(system)
    dsa = np.asarray(dsa, dtype=float)
    dnf = np.asarray(dnf, dtype=float)/k_hot                        # D4: control factor held
    # node power map (n_T x N): dP_j/P0 per unit dx (phi entries only)
    rows = np.tile(node, G)
    cols = np.arange(G*n)
    vals = (nu_crit*dx[None, :]/Pi0).ravel()
    keep = vals != 0
    Pmat = sp.csc_matrix((vals[keep], (rows[keep], cols[keep])), shape=(nT, N))
    # direct feedback power fraction per K, e[c, j]
    e = np.array([_fbm._node_sum(node, nT, (dnf[c][:, None]*phi0*dx[None, :]).sum(axis=0)/Pi0)
                  for c in range(2)])
    pi = _fbm._node_sum(node, nT, prod_cells/Pi0)
    # B_T (N x 2 n_T): minus the forcing of the channel's cross-section change
    bt_r, bt_c, bt_v = [], [], []
    ones = np.ones(n)
    cell = np.arange(n)
    for c in range(2):
        col = c*nT+node
        neut = np.zeros((G, n), dtype=complex)
        prec = None
        if np.any(dnf[c] != 0):
            b_n, b_c = perturbations.fission_forcing(phi0, ones, dnf[c], system.precursors,
                                                     group=None, chi_prompt=system.chi_prompt)
            neut = neut-b_n
            prec = -b_c
        for g in np.flatnonzero(dsa[c]):
            neut[g] = neut[g]-perturbations.absorption_source(phi0, ones, dsa[c, g], int(g))[g]
        for g in range(G):
            bt_r.append(g*n+cell)
            bt_c.append(col)
            bt_v.append(neut[g])
        if prec is not None:
            for k in range(C):
                bt_r.append(G*n+k*n+cell)
                bt_c.append(col)
                bt_v.append(prec[k])
    p = flowing._group_arrays(system.medium)
    laws = _laws(model.channels, system)        # card TASK-20261211-02 DV4; None: unchanged
    D_cells = scatter_cells = None
    if laws is not None:
        if state.D is None and (np.any(np.asarray(state.salt_K) != 0)
                                or np.any(np.asarray(state.graphite_K) != 0)):
            raise ValueError('at_power: the state has nonzero temperatures but no per-cell D and '
                             'scatter for the model\'s D and scatter laws (card TASK-20261211-02 '
                             'DV4; dataclasses.replace drops them): solve the state again')
        D_cells = (np.repeat(np.asarray(p['D'], dtype=float)[:, None], n, axis=1)
                   if state.D is None else np.asarray(state.D, dtype=float))
        scatter_cells = (np.repeat(np.asarray(p['scatter'], dtype=float)[:, :, None], n, axis=2)
                         if state.scatter is None else np.asarray(state.scatter, dtype=float))
        _law_columns(bt_r, bt_c, bt_v, system, laws[0], laws[1], D_cells, phi0, node, nT)
    r_, c_, v_ = (np.concatenate(bt_r), np.concatenate(bt_c), np.concatenate(bt_v))
    keep = v_ != 0
    B_T = sp.csc_matrix((v_[keep], (r_[keep], c_[keep])), shape=(N, 2*nT), dtype=complex)
    rates = st['rates']
    coupling = sp.vstack([sp.diags(-rates['power_salt'], 0, format='csc')@Pmat,
                          sp.diags(-rates['power_graphite'], 0, format='csc')@Pmat],
                         format='csc')
    cells = {k: np.repeat(np.asarray(p[k])[:, None], n, axis=1)
             for k in ('D', 'v', 'chi_prompt')}
    if laws is not None:                # DV4: the state's per-cell D and scatter in A
        cells['D'] = D_cells
        cells['scatter'] = scatter_cells
    st.update(system=sysk, reference_system=system, feedback=model, state=state, Pi0=Pi0,
              dsa=dsa, dnf=dnf, Pmat=Pmat, e=e, node_power_fraction=pi, B_T=B_T,
              coupling=coupling, medium_arrays=p, cells=cells, k_hot=k_hot,
              D_cells=(cells['D'] if D_cells is None else D_cells))
    ds = None
    if model.decay_heat_active:         # card P4: the families in the block
        ds = _dh.kernel_setup(sysk, model.decay_heat, nu=nu_crit, phi0=phi0, dnf=dnf, Pi0=Pi0,
                              partition=part, thermal=th)
        ds['steady'] = state.decay_heat_steady
    st['decay'] = ds
    return st


def _open_block_state(st: dict, w: float) -> sp.csc_matrix:
    """A(omega) of the state: coupled_block_arrays on the per-cell sigma_a
    and nu_crit, every other argument as flowing.coupled_block passes it;
    with D and scatter laws (card TASK-20261211-02 DV4) the state's
    per-cell D (G, n) and scatter (G, G, n)."""
    system, state, p, cells = st['system'], st['state'], st['medium_arrays'], st['cells']
    return sp.csc_matrix(flowing.coupled_block_arrays(
        system.mesh, cells['D'], cells['v'], np.asarray(state.sigma_a, dtype=float),
        np.asarray(state.nu_crit, dtype=float), p['u'], system.precursors, w,
        system.loop_time_s, system.return_fraction, cells.get('scatter', p['scatter']),
        system.faces[0], system.faces[1], None, None, groups=p['G'],
        chi_prompt=cells['chi_prompt']),
        dtype=complex)


def _law_columns(bt_r: list, bt_c: list, bt_v: list, system, dD: np.ndarray, dS: np.ndarray,
                 D_cells: np.ndarray, phi0: np.ndarray, node: np.ndarray, nT: int) -> None:
    """Card TASK-20261211-02 DV4 (D3 about the state): append to the B_T
    entry lists the leakage part -L'(D_i)[dD[c, g] 1_{N_j}] phi0_g
    (density_void.leakage_columns at the state's per-cell D_g,i: the
    series-resistance form at every face, NRH 5) and the removal part
    +dS[c, g, h] phi0_h on row h, -dS[c, g, h] phi0_h on row g, in the
    column of channel c (0 salt, 1 graphite: zero for the D2 law) and node
    j; neutron rows only, dD and dS not divided by k_hot (NRH 52)."""
    G, n = system.G, system.n
    cell = np.arange(n)
    for c in range(2):
        for g in np.flatnonzero(dD[c]):
            r_, j_, v_ = _dv.leakage_columns(system.mesh, D_cells[g], float(dD[c, g]), phi0[g],
                                             node, system.faces[0], system.faces[1])
            bt_r.append(g*n+r_)
            bt_c.append(c*nT+j_)
            bt_v.append(v_.astype(complex))
        for g in range(G):
            for h in range(G):
                if g != h and dS[c, g, h] != 0:
                    v_ = dS[c, g, h]*phi0[h]
                    bt_r += [h*n+cell, g*n+cell]
                    bt_c += [c*nT+node, c*nT+node]
                    bt_v += [v_.astype(complex), (-v_).astype(complex)]


def _pressure_parts_state(st: dict, mode):
    """(b_n (G, n), b_C (C, n) or None, dm (n,)) of a density_void.
    PressureMode about the state (card TASK-20261211-02 DV4), per unit
    dP/P0: minus the one-node B_T column of SaltExpansion(c_P/(1 - alpha0),
    shares) built as the channels' (reference-value derivatives; the
    nu_sigma_f part divided by k_hot through perturbations.fission_forcing
    with the state's phi0; absorption; the leakage part at the state's
    per-cell D; removal), and its direct fission-power fraction per cell
    (1/Pi0) sum_g dnu_sigma_f,g/k_hot phi0_g,i dx_i (complex)."""
    sysr = st['reference_system']
    mode._check(sysr)
    exp = mode.expansion
    G, n, C = sysr.G, sysr.n, sysr.C
    phi0 = np.asarray(st['state'].phi0, dtype=float)
    dsa, dnf = exp.derivatives(sysr)
    dD = exp.leakage_derivatives(sysr)
    dS = exp.removal_derivatives(sysr)
    dnf0 = np.asarray(dnf[0], dtype=float)/st['k_hot']
    ones = np.ones(n)
    neut = np.zeros((G, n), dtype=complex)
    b_c = None
    if np.any(dnf0 != 0):
        f_n, f_c = perturbations.fission_forcing(phi0, ones, dnf0, sysr.precursors, group=None,
                                                 chi_prompt=sysr.chi_prompt)
        neut = neut+f_n
        b_c = f_c if C else None
    for g in np.flatnonzero(dsa[0]):
        neut[g] = neut[g]+perturbations.absorption_source(phi0, ones, dsa[0, g], int(g))[g]
    r_l, c_l, v_l = [], [], []
    _law_columns(r_l, c_l, v_l, sysr, np.array([dD[0], np.zeros(G)]),
                 np.array([dS[0], np.zeros((G, G))]), st['D_cells'], phi0,
                 np.zeros(n, dtype=int), 1)
    b_n = neut.ravel()
    if v_l:                             # forcing = minus the B_T column
        np.add.at(b_n, np.concatenate(r_l), -np.concatenate(v_l))
    b_n = b_n.reshape(G, n)
    dx = np.asarray(sysr.mesh.cell_widths, dtype=float)
    dm = ((dnf0[:, None]*phi0).sum(axis=0)*dx/st['Pi0']).astype(complex)
    return b_n, b_c, dm


def _augmented_state(st: dict, w: float):
    A = _open_block_state(st, w)
    T = _fbm._thermal_matrix(st, w)
    Z = sp.bmat([[A, st['B_T']], [st['coupling'], T]], format='csc')
    return sp.csc_matrix(Z, dtype=complex), A, T


def _relative_scale(st: dict, t, wg: np.ndarray) -> np.ndarray:
    """(G, n): the state's per-cell sigma_a (absorption) or nu_crit
    (fission); a weighted group with a zero value in some cell raises."""
    state = st['state']
    key = 'sigma_a' if t.kind == 'absorption' else 'nu_sigma_f'
    X = np.asarray(state.sigma_a if t.kind == 'absorption' else state.nu_crit, dtype=float)
    for g in np.flatnonzero(wg):
        if np.any(X[g] == 0):
            i = int(np.flatnonzero(X[g] == 0)[0])
            raise ValueError(f'relative {t.kind} amplitude of group {int(g)}: the state per-cell '
                             f'{key} is 0 in cell {i} (a relative amplitude scales with the '
                             'per-cell critical cross section; use 1/cm)')
    return X


def _term_forcing(st: dict, t, w: float):
    """(b_n (G, n), b_C (C, n) or None) of one term about the state."""
    sysk = st['system']
    if t.kind == 'source' or t.unit != noise_sim.RELATIVE:
        return t.forcing(sysk, w)        # no cross-section scale: the system's own forcing
    G = sysk.G
    wg = noise_sim._weights(t.groups, G, f'{t.kind} term')
    X = _relative_scale(st, t, wg)
    shape = t.shape.cell_values(sysk, w)
    phi0 = sysk.phi0
    if t.kind == 'absorption':
        b = None
        for g in np.flatnonzero(wg):
            v = perturbations.absorption_source(phi0, shape*X[g], t.coefficient*wg[g], int(g))
            b = v if b is None else b+v
        return b, None
    b_n, b_c = None, None
    for h in np.flatnonzero(wg):
        n_, c_ = perturbations.fission_forcing(phi0, shape*X[h], t.coefficient*wg[h],
                                               sysk.precursors, group=int(h),
                                               chi_prompt=sysk.chi_prompt)
        b_n = n_ if b_n is None else b_n+n_
        b_c = c_ if b_c is None else b_c+c_
    return b_n, (b_c if sysk.C else None)


def _mode_forcing(st: dict, mode, w: float):
    if isinstance(mode, _dv.PressureMode):      # card TASK-20261211-02 DV4
        b_n, b_c, _ = _pressure_parts_state(st, mode)
        return b_n, b_c
    b_n, b_c = None, None
    for t in mode.terms:
        n_, c_ = _term_forcing(st, t, w)
        b_n = n_ if b_n is None else b_n+n_
        if c_ is not None:
            b_c = c_ if b_c is None else b_c+c_
    return b_n, b_c


def _direct_power_state(st: dict, mode, w: float) -> np.ndarray:
    """dm_j: the mode's direct power fraction per node, (1/Pi0) sum_{i in
    N_j} sum_g dnu_sigma_f,g,i phi0_g,i dx_i of its fission terms, the
    relative amplitude scaled by nu_crit,g,i; zero for other terms and the
    inlet mode."""
    sysk = st['system']
    nT = st['n_nodes']
    out = np.zeros(nT, dtype=complex)
    if isinstance(mode, _fbm.InletTemperatureMode):
        return out
    if isinstance(mode, _dv.PressureMode):      # card TASK-20261211-02 DV4
        return out+_fbm._node_sum(st['partition']['node_of_cell'], nT,
                                  _pressure_parts_state(st, mode)[2])
    G = sysk.G
    dx = np.asarray(sysk.mesh.cell_widths, dtype=float)
    for t in mode.terms:
        if t.kind != 'fission':
            continue
        wg = noise_sim._weights(t.groups, G, f'{t.kind} term')
        shape = t.shape.cell_values(sysk, w)
        if t.unit == noise_sim.RELATIVE:
            delta = t.coefficient*wg[:, None]*_relative_scale(st, t, wg)      # (G, n)
        else:
            delta = (t.coefficient*wg)[:, None]*np.ones((1, sysk.n))
        cells = (delta*sysk.phi0).sum(axis=0)*shape*dx/st['Pi0']
        out = out+_fbm._node_sum(st['partition']['node_of_cell'], nT, cells)
    return out


def _direct_power_cells_state(st: dict, mode, w: float) -> np.ndarray:
    """dm_i (n,): the per-cell form of _direct_power_state (card P4)."""
    sysk = st['system']
    out = np.zeros(sysk.n, dtype=complex)
    if isinstance(mode, _fbm.InletTemperatureMode):
        return out
    if isinstance(mode, _dv.PressureMode):      # card TASK-20261211-02 DV4
        return out+_pressure_parts_state(st, mode)[2]
    G = sysk.G
    dx = np.asarray(sysk.mesh.cell_widths, dtype=float)
    for t in mode.terms:
        if t.kind != 'fission':
            continue
        wg = noise_sim._weights(t.groups, G, f'{t.kind} term')
        shape = t.shape.cell_values(sysk, w)
        if t.unit == noise_sim.RELATIVE:
            delta = t.coefficient*wg[:, None]*_relative_scale(st, t, wg)      # (G, n)
        else:
            delta = (t.coefficient*wg)[:, None]*np.ones((1, sysk.n))
        out = out+(delta*sysk.phi0).sum(axis=0)*shape*dx/st['Pi0']
    return out


def _rhs_parts_state(st: dict, mode, w: float):
    """(b_m (N,), the inlet row (2 n_T,), dm (n,) per cell) about the state."""
    N, G, n, nT = st['N'], st['G'], st['n'], st['n_nodes']
    b = np.zeros(N, dtype=complex)
    bT = np.zeros(2*nT, dtype=complex)
    if isinstance(mode, _fbm.InletTemperatureMode):
        bT[0] = st['rates']['flow'][0]
        return b, bT, np.zeros(n, dtype=complex)
    b_n, b_c = _mode_forcing(st, mode, w)
    b[:G*n] = np.asarray(b_n).ravel()
    if b_c is not None:
        b[G*n:] = np.asarray(b_c).ravel()
    return b, bT, _direct_power_cells_state(st, mode, w)


def _rhs_state(st: dict, mode, w: float) -> tuple[np.ndarray, np.ndarray]:
    """(b_m (N,), b_T,m (2 n_T,)) of a mode at omega about the state."""
    N, G, n, nT = st['N'], st['G'], st['n'], st['n_nodes']
    b = np.zeros(N, dtype=complex)
    bT = np.zeros(2*nT, dtype=complex)
    if isinstance(mode, _fbm.InletTemperatureMode):
        bT[0] = st['rates']['flow'][0]
        return b, bT
    b_n, b_c = _mode_forcing(st, mode, w)
    b[:G*n] = np.asarray(b_n).ravel()
    if b_c is not None:
        b[G*n:] = np.asarray(b_c).ravel()
    dm = _direct_power_state(st, mode, w)
    bT[:nT] = st['rates']['power_salt']*dm
    bT[nT:] = st['rates']['power_graphite']*dm
    return b, bT


def _state_summary(state: AtPowerState) -> dict:
    return dict(kind=RECORD_KIND, control=state.control, power_W=float(state.power_W),
                k_hot=float(state.k_hot), k_iso=float(state.k_iso),
                k_hot_over_k_iso_minus_1=float(state.k_hot)/float(state.k_iso)-1.0,
                inlet_K=float(state.inlet_K), outlet_K=state.outlet_K,
                inlet_offset_K=float(state.inlet_offset_K), loop_return_rho=state.loop_return,
                n_nodes=state.n_nodes, iterations=state.iterations,
                last_change_K=(float(state.history[-1]) if state.history else None))


def augmented_block(state, omega, modes=None) -> dict:
    """The closed-loop block about the state at omega (D4): matrix (csc,
    (N + 2 n_T) square; unknowns z = (dx, theta), dx the noise_sim state
    (phi_1..phi_G, C_1..C_C per cell), theta = (T, Gamma) in K), with its
    parts A (the state's open-loop block), B_T, coupling (the -P rows,
    2 n_T x N), T (thermal rows) and power_map (n_T x N: dP_j/P0 per unit
    dx); with modes (noise_sim.Mode / feedback.InletTemperatureMode /
    density_void.PressureMode, card TASK-20261211-02 DV4) also rhs (M, N +
    2 n_T), the right sides (b_m, b_T,m), and mode_names.
    record: inputs (the model at the state's power), scaling, the state
    summary, environment."""
    _check_state(state)
    w = _fbm._check_omega(omega)
    st = _kernel_setup(state)
    ds = st['decay']
    if ds is not None:                  # card P4: z = (dx, theta, e_1..e_K)
        om = _dh.Omega(ds, w, _open_block_state(st, w), st['B_T'], _fbm._bare_thermal(st, w))
        out = dict(matrix=om.Z, A=om.A, B_T=st['B_T'].copy(), coupling=om.coupling.copy(),
                   T=om.T, power_map=st['Pmat'].copy(), deposition_map=om.Dep0.copy(),
                   emitter_coupling=[d.copy() for d in om.Dep_e],
                   emitter_rows=[blk.op.copy() for blk in om.blocks],
                   n_state=st['N'], n_nodes=st['n_nodes'], n_emitter=ds['n_emitter'],
                   omega_rad_s=w,
                   layout=('z = (phi_1..phi_G, C_1..C_C per cell, T_0..T_{n_T-1}, '
                           'Gamma_0..Gamma_{n_T-1}, e_1..e_K per cell)'),
                   record=dict(kind=BLOCK_KIND, omega_rad_s=w, inputs=st['feedback'].describe(),
                               derived=_fbm._derived(st), linearization=LINEARIZATION,
                               open_loop_block=OPEN_LOOP_BLOCK, state=_state_summary(state),
                               decay_heat=_dh.kernel_record(ds, ds.get('steady')),
                               environment=_fbm._environment()))
        acc = (_fbm._channels_accounting(st['feedback'].channels) if modes is None
               else None)
        if modes is not None:
            modes, acc = _fbm._resolve_modes(modes, st['system'], st['feedback'].channels)
            out['rhs'] = np.array([om.rhs(*_rhs_parts_state(st, m, w)) for m in modes])
            out['mode_names'] = [m.name for m in modes]
        if acc is not None:             # card TASK-20261211-02 DV2, D7
            out['record']['accounting'] = acc
        return out
    Z, A, T = _augmented_state(st, w)
    out = dict(matrix=Z, A=A, B_T=st['B_T'].copy(), coupling=st['coupling'].copy(), T=T,
               power_map=st['Pmat'].copy(), n_state=st['N'], n_nodes=st['n_nodes'],
               omega_rad_s=w,
               layout=('z = (phi_1..phi_G, C_1..C_C per cell, T_0..T_{n_T-1}, '
                       'Gamma_0..Gamma_{n_T-1})'),
               record=dict(kind=BLOCK_KIND, omega_rad_s=w, inputs=st['feedback'].describe(),
                           derived=_fbm._derived(st), linearization=LINEARIZATION,
                           open_loop_block=OPEN_LOOP_BLOCK, state=_state_summary(state),
                           environment=_fbm._environment()))
    if state.feedback.decay_heat is not None:
        out['record']['decay_heat'] = _dh.zero_record(state.feedback.decay_heat)
    acc = _fbm._channels_accounting(st['feedback'].channels) if modes is None else None
    if modes is not None:
        modes, acc = _fbm._resolve_modes(modes, st['system'], st['feedback'].channels)
        rhs = []
        for m in modes:
            b, bT = _rhs_state(st, m, w)
            rhs.append(np.concatenate([b, bT]))
        out['rhs'] = np.array(rhs)
        out['mode_names'] = [m.name for m in modes]
    if acc is not None:                 # card TASK-20261211-02 DV2, D7
        out['record']['accounting'] = acc
    return out


def _check_detectors(detectors, system) -> tuple:
    detectors = tuple(detectors)
    if not detectors or not all(isinstance(d, noise_sim.Detector) for d in detectors):
        raise ValueError('detectors must be a nonempty sequence of noise_sim.Detector')
    if len({d.name for d in detectors}) != len(detectors):
        raise ValueError('detector names must be unique')
    y0 = np.array([d.steady(system) for d in detectors])
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is '
                             "not positive ('own' normalization)")
        d.group_weights(system.G)
    return detectors, y0


def kernel(state, modes, detectors, omega_rad_s, *, route: str = 'augmented',
           return_states: bool = False) -> dict:
    """Closed-loop K[omega, detector, mode] per unit mode amplitude,
    linearized about the at-power state (D4).

    state: an AtPowerState (at_power.solve). modes: noise_sim.Mode,
    feedback.InletTemperatureMode and (card TASK-20261211-02 DV4)
    density_void.PressureMode (its column about the state: module
    docstring), unique names (a
    density_void.AttributedMode solves as its wrapped mode; the accounting
    rules of card TASK-20261211-02 DV2 apply, and record['accounting'] is
    added as in feedback.kernel); detectors:
    noise_sim.Detector, unique names (their y0 is the state's phi0
    functional). route: 'augmented' (of record: one splu of the augmented
    block per omega, every mode solved and refined once on the same
    factors) or 'loop' (one splu of the state's open-loop block, X_T =
    A^-1 B_T, dense S = T + P X_T).

    Returns the keys of feedback.kernel: omega_rad_s, f_hz, K (F, D, M),
    y0 (D,), backward_error (F, M) (componentwise, against the augmented
    block), the band and advected flags, orientation, units, modes,
    detectors, system, conventions, K_open (F, D, M) (the open-loop kernel
    solved on the state's own block; 0 for an inlet mode), dT_salt and
    dT_graphite (F, M, n_T) (K), dT_outlet (F, M), power (F, M) (dP/P0 of
    the whole core), thermal_backward_error (F, M), thermal_above_omega_res
    with thermal_omega_res, feedback (the model at the state's power),
    response and record. return_states=True adds states (F, M, N + 2 n_T)
    (each mode's z = (dx, theta) as the route solved it) and
    delta_phi_open (F, M, G, n) (the open-loop flux response on the
    state's block; 0 for an inlet mode).

    Decay heat (card P4): as feedback.kernel with decay heat, the family
    production from the state's nu_crit and phi0: the emitter unknowns
    in the block and states, deposited_power (F, M), record['decay_heat']
    (with the state's steady deposition); route 'augmented' refines every
    mode on the same factors with a double-double residual
    (decay_heat.refined_solve, REFINE_STEPS steps; card P4-fix1).

    ValueError: a state that is not an AtPowerState; omega <= 0 (or not a
    nonempty 1-D real array); an unknown route; duplicate mode or detector
    names; a relative amplitude on a group whose per-cell cross section is
    zero in some cell; and the refusals of the mode and detector
    builders."""
    _check_state(state)
    if not isinstance(route, str) or route not in ROUTES:
        raise ValueError(f'route must be one of {ROUTES}, got {route!r}')
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    st = _kernel_setup(state)
    sysk = st['system']
    model = st['feedback']
    # card TASK-20261211-02 DV2: attributed modes unwrapped, rules A-F applied
    # card TASK-20261211-02 DV4: a density_void.PressureMode is accepted
    modes, acc = _fbm._resolve_modes(modes, sysk, model.channels)
    detectors, y0 = _check_detectors(detectors, sysk)
    M, D, F = len(modes), len(detectors), omega.size
    nT, N, G, n = st['n_nodes'], st['N'], st['G'], st['n']
    ds = st['decay']
    nE = 0 if ds is None else ds['n_emitter']
    deposited = None if ds is None else np.empty((F, M), dtype=complex)
    is_inlet = np.array([isinstance(m, _fbm.InletTemperatureMode) for m in modes])
    K = np.empty((F, D, M), dtype=complex)
    K_open = np.empty((F, D, M), dtype=complex)
    be = np.empty((F, M))
    be_th = np.empty((F, M))
    dT_s = np.empty((F, M, nT), dtype=complex)
    dT_g = np.empty((F, M, nT), dtype=complex)
    power = np.empty((F, M), dtype=complex)
    states = np.empty((F, M, N+2*nT+nE), dtype=complex) if return_states else None
    dphi_open = np.empty((F, M, G, n), dtype=complex) if return_states else None
    for k, w in enumerate(omega):
        if ds is not None:              # card P4: the decay-heat block
            A = _open_block_state(st, w)
            om = _dh.Omega(ds, w, A, st['B_T'], _fbm._bare_thermal(st, w))
            Z = om.Z
            parts = [_rhs_parts_state(st, m, w) for m in modes]
            rfull = [om.rhs(*pt) for pt in parts]
            lu_A = splu(A)
            X_ms = [np.zeros(N, dtype=complex) if is_inlet[jm] else lu_A.solve(pt[0])
                    for jm, pt in enumerate(parts)]
            zs = (om.solve_augmented(rfull) if route == 'augmented' else
                  om.solve_loop(lu_A, parts, X_ms=X_ms))
        else:
            Z, A, T = _augmented_state(st, w)
            rhs = [_rhs_state(st, m, w) for m in modes]
            rfull = [np.concatenate(x) for x in rhs]
            lu_A = splu(A)
            X_ms = [np.zeros(N, dtype=complex) if is_inlet[jm] else lu_A.solve(b)
                    for jm, (b, _) in enumerate(rhs)]
            if route == 'augmented':
                lu = splu(Z)
                zs = []
                for b, bT in rhs:
                    r = np.concatenate([b, bT])
                    z = lu.solve(r)
                    zs.append(z+lu.solve(r-Z@z))       # one refinement step, same factors
            else:
                Pth = -st['coupling']
                X_T = lu_A.solve(st['B_T'].toarray())
                S = T.toarray()+Pth@X_T
                zs = []
                for (b, bT), X_m in zip(rhs, X_ms):
                    th = np.linalg.solve(S, bT+Pth@X_m)
                    zs.append(np.concatenate([X_m-X_T@th, th]))
        phis, phis_open = [], []
        for jm, (m, z) in enumerate(zip(modes, zs)):
            if not (np.all(np.isfinite(z)) and np.all(np.isfinite(X_ms[jm]))):
                raise FloatingPointError(f'non-finite at-power solve at omega = {w}')
            be[k, jm], be_th[k, jm] = _fbm._backward_errors(Z, z, rfull[jm], N)
            th = z[N:N+2*nT]
            dT_s[k, jm], dT_g[k, jm] = th[:nT], th[nT:]
            power[k, jm] = _fbm._system_power(st, z[:N], th, _direct_power_state(st, m, w))
            if ds is not None:
                deposited[k, jm] = om.deposited(z, parts[jm][2])
            phis.append(z[:G*n].reshape(G, n))
            phis_open.append(X_ms[jm][:G*n].reshape(G, n))
            if states is not None:
                states[k, jm] = z
        delta_phi = np.array(phis)
        delta_open = np.array(phis_open)
        if dphi_open is not None:
            dphi_open[k] = delta_open
        for j, d in enumerate(detectors):
            K[k, j] = d.apply(sysk, delta_phi, w, y0[j])
            K_open[k, j] = d.apply(sysk, delta_open, w, y0[j])
    flags = spectra.band_flags(omega, sysk.verified_band_rad_s)
    res = noise_sim.advected_omega_res(sysk)
    adv = np.array([(not is_inlet[jm]) and m.advected for jm, m in enumerate(modes)])
    above = np.zeros((F, M), dtype=bool)
    if adv.any():
        bound = res['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    if res is not None:
        res = dict(res, modes=[m.name for jm, m in enumerate(modes) if adv[jm]])
    tres = _fbm.thermal_omega_res(sysk, model)
    t_above = None if tres is None else omega > tres['omega_T_rad_s']
    units = [[(f'({d.unit()}) per unit mode amplitude (K of inlet salt temperature)'
               if is_inlet[jm] else
               f'({d.unit()}) per unit mode amplitude ({_dv.PRESSURE_UNIT_TEXT})'
               if isinstance(m, _dv.PressureMode) else
               f'({d.unit()}) per unit mode amplitude ({noise_sim.UNIT_TEXT[m.unit]})')
              for jm, m in enumerate(modes)] for d in detectors]
    out = dict(omega_rad_s=omega, f_hz=f_hz, K=K, y0=y0, backward_error=be,
               verified_band_rad_s=sysk.verified_band_rad_s, **flags,
               advected_above_omega_res=above, advected_omega_res=res,
               orientation='K[f, detector, mode], evaluated at omega_rad_s = 2 pi f_hz',
               units=units, modes=[m.describe() for m in modes],
               detectors=[d.describe(sysk) for d in detectors],
               system=sysk.describe(), conventions=spectra.conventions(),
               K_open=K_open, dT_salt=dT_s, dT_graphite=dT_g,
               dT_outlet=dT_s[:, :, -1].copy(), power=power, thermal_backward_error=be_th,
               thermal_above_omega_res=t_above, thermal_omega_res=tres,
               feedback=model.describe(),
               **({} if states is None else dict(states=states, delta_phi_open=dphi_open)),
               **({} if deposited is None else dict(deposited_power=deposited)),
               response=('first-order linear response about the self-consistent at-power '
                         'steady state with temperature reactivity feedback (closed loop, '
                         'card TASK-20261111-01 D4)'),
               record=dict(kind=KERNEL_KIND, route=route, used=route,
                           solve=(_fbm._solve_text(ds) if route == 'augmented' else
                                  'one splu of the open-loop block per omega; X_m, X_T = '
                                  'A^-1 B_T, dense S = T + P X_T, theta = S^-1 (b_T + P X_m), '
                                  'dx = X_m - X_T theta'),
                           open_loop=('K_open: one splu of the state open-loop block per '
                                      'omega, every mode solved with it'),
                           linearization=LINEARIZATION, open_loop_block=OPEN_LOOP_BLOCK,
                           state=_state_summary(state), inputs=model.describe(),
                           derived=_fbm._derived(st),
                           **({} if model.decay_heat is None else dict(
                               decay_heat=(_dh.zero_record(model.decay_heat) if ds is None
                                           else _dh.kernel_record(ds, ds.get('steady'))))),
                           backward_error='against the augmented block (all rows)',
                           thermal_backward_error=(
                               'the thermal rows of the augmented block' if ds is None else
                               'the thermal and decay-heat family rows of the augmented block'),
                           flags=dict(thermal_omega_res=tres,
                                      thermal_above_count=(None if t_above is None
                                                           else int(t_above.sum())),
                                      below_verified_band_count=int(
                                          np.sum(flags['below_verified_band'])),
                                      above_verified_band_count=int(
                                          np.sum(flags['above_verified_band']))),
                           environment=_fbm._environment(),
                           **({} if acc is None else dict(accounting=acc))))
    return out


__all__ = ['AtPowerState', 'solve', 'kernel', 'augmented_block', 'CONTROLS', 'POWER_RTOL',
           'DEFAULT_TOL_K', 'DEFAULT_MAX_ITER', 'ROUTES']
