"""Reactivity feedback through temperature (card TASK-20261027-03 P1):
the thermal model, the reactivity channels and the closed-loop
frequency-domain kernel ``K[omega, detector, mode]`` of the coupled
neutronics-thermal system on the 1-D slabs of :mod:`msrnoise.noise_sim`.

Model (card D1-D7; harmonic convention exp(+i omega t), s = i omega):

* **Nodes (D1).** A thermal node j = 0..n_T-1 is a contiguous block of
  cells N_j of length l_j and weight w_j = l_j / sum_k l_k (one node:
  w_0 = 1 exactly). ``nodes=1`` is the lumped core (one well-mixed node,
  outlet = node), ``nodes='cells'`` one node per cell (1-D advected
  salt), or explicit node edges in cm, 0 = x_0 < x_1 < ... < x_n_T = L,
  each on a cell face (within 1e-12 L). Per node the salt temperature
  deviation T_j and the graphite deviation Gamma_j (K).
* **Power (D2).** Instantaneous fission power proportional to
  production, P = P0 at the steady state:
  dP_j/P0 = (1/Pi0) sum_{i in N_j} sum_g [nu_sigma_f,g dphi_g,i +
  dnu_sigma_f,g,i phi0_g,i] dx_i, Pi0 = sum_i sum_g nu_sigma_f,g phi0_g,i
  dx_i (1 for the unit-production phi0 of every noise_sim system); the
  linear model drops dnu_sigma_f dphi. No decay heat unless
  ``FeedbackModel.decay_heat`` is set (next item).
* **Decay heat (card TASK-20261111-01 P4, D5; ``msrnoise.decay_heat``).**
  ``FeedbackModel(decay_heat=DecayHeat(...))``: a fraction f_d of the
  fission energy is deposited with delay by families, fixed in place
  (exact factor f lambda/(lambda + s) on the local fission power) or
  carried by the salt (gamma_noise._Block 'plug_linear' rows, one set of
  outlet-edge unknowns per family in the augmented block, loop return
  r_k exp(-(lambda_k + s) tau_L)); the thermal rows take the deposited
  node power, q_j = (1 - f_d) dP_j + family deposition, split to salt and
  graphite by gamma (the prompt part) and each family's gamma_k. The
  family production counts every fission and includes the feedback's
  and the mode's direct terms. ``power`` stays the fission power;
  ``deposited_power`` is new. decay_heat=None, or every power_fraction
  exactly 0.0: every path and array unchanged, bit for bit.
* **Thermal rows (D3).** Totals: P0 (W), salt heat capacity in the core
  M_f (J/K), graphite M_g (J/K), salt-graphite conductance hA (W/K), salt
  power fraction gamma, loop return fraction r_T; flowing Wc = M_f u/L
  (W/K); stagnant a sink K_s (W/K) to a coolant held at its steady
  temperature::

      w_j M_f s T_j     = gamma dP_j - Wc (T_j - T_{j-1}) - w_j hA (T_j - Gamma_j)
                          [stagnant: - w_j K_s T_j, no Wc term]
      w_j M_g s Gamma_j = (1 - gamma) dP_j + w_j hA (T_j - Gamma_j)
      T_{-1} = r_T exp(-s tau_L) T_{n_T-1} + dT_in   (loop, tau_L = loop_time_s)
      T_{-1} = dT_in                                 (open inlet; r_T unused)

  With ``nodes='cells'`` on a uniform mesh Wc/(w_j M_f) = u/dx: the
  first-order upwind rows of the precursors. Rows are stored in RATE
  form (each salt row divided by w_j M_f, each graphite row by w_j M_g;
  units 1/s on temperatures in K).
* **Channels (D4).** Production form (default): every group and cell of
  node j, dnu_sigma_f,g = nu_sigma_f,g (alpha_s T_j + alpha_g Gamma_j),
  dsigma_a = 0; a uniform dT multiplies k by (1 + alpha dT) exactly.
  Derivative form: per group dsigma_a,g = a_s,g T + a_g,g Gamma and
  dnu_sigma_f,g = f_s,g T + f_g,g Gamma (1/(cm K)); density_channels builds
  it from an expansion coefficient. The changes enter the block as a
  fission / absorption perturbation does: prompt-only fission (1 - beta_h)
  born with chi_prompt on the neutron rows, the births beta_ih on the
  precursor rows (perturbations.fission_forcing); no leakage channel.
  Salt expansion (card TASK-20261211-02 DV1; density_void.SaltExpansion,
  opt-in): per K of node salt temperature dsigma_a,g = -beta_V s_a,g
  sigma_a,g, dnu_sigma_f,g = -beta_V s_f,g nu_sigma_f,g (as
  density_channels), dD_g = +beta_V s_D,g D_g and dscatter[g, h] = -beta_V
  s_S,h scatter[g, h] (g != h); B_T's salt columns gain on the neutron rows
  the leakage part -L'(D_g)[dD_g 1_{N_j}] phi0_g (density_void.
  leakage_derivative, the series-resistance face conductance) and the
  removal part (+dscatter phi0_h on row h, -dscatter phi0_h on row g);
  precursor rows and the direct power term unchanged; reactivity_coefficients
  moves D and scatter too. A CellSystem and time_domain refuse it, and
  at_power accepts it (card TASK-20261211-02 DV4); the other channel
  classes are unchanged, bit for bit.
  One accounting of each effect (card TASK-20261211-02 DV2; opt-in):
  every channel class has effects (density_void.EFFECTS); a production or
  derivative salt coefficient carries salt_temperature (the total; keyword
  salt_effect='salt_temperature.spectral' declares it the non-density
  rest), its graphite coefficient graphite_temperature, SaltExpansion
  salt_temperature.density; a zero coefficient carries none.
  density_void.ChannelSet sums parts (refusing overlapping effects, rule
  A); a density_void.AttributedMode solves as its wrapped mode and is
  refused when its effect overlaps a feedback part's (rule B); kernel and
  augmented_block apply the rules on every call and record['accounting']
  (density_void.accounting) when the model holds a ChannelSet or a
  SaltExpansion or a mode is attributed; otherwise no key.
  Void feedback and the pressure mode (card TASK-20261211-02 DV3; opt-in):
  density_void.VoidChannels(law, shares) is the channel
  SaltExpansion(c_T/(1 - alpha0), shares) of the void law's temperature
  part (effect void.temperature), accepted alone or in a ChannelSet;
  density_void.PressureMode is a driver mode (amplitude dP/P0, uniform,
  quasi-static; effect void.pressure): its forcing is the negative of
  SaltExpansion(c_P/(1 - alpha0), shares)'s one-node B_T column, its
  direct power enters the thermal rows as a fission mode's, its K_open
  (and, in the zero short-circuit, its K) is solved on the open-loop block
  as noise_sim solves a mode; rule F: one void law per call (by value).
  A CellSystem refuses both; at_power accepts them (card TASK-20261211-02
  DV4) and time_domain refuses them.
* **The medium as given is the at-power medium (D5):** the critical
  steady state is the system's own; P0 sets the power-to-temperature gain.
* **Closed loop (D6).** At omega, z = (dx, theta), theta = (T, Gamma)::

      [ A(omega)  B_T      ] [dx   ]   [ b_m   ]
      [ -P        T(omega) ] [theta] = [ b_T,m ]

  A the open-loop block (flowing.coupled_block, or operators.noise_block
  for a stagnant system), B_T theta = (dA/dtheta) x0 theta, P the map from
  dx to the node power rates, T(omega) the thermal rows including the
  feedback's direct power term, b_m the noise_sim forcing, b_T,m the mode's
  direct power term (fission modes) or the inlet row (inlet mode). Route
  'augmented' (A, of record): one splu of the sparse block per omega,
  every mode solved with it and refined by one step of fixed-precision
  iterative refinement on the same factors (the block mixes temperatures
  in K with neutron and precursor deviations many orders smaller; the
  plain LU solve leaves componentwise backward errors up to about 1e-9
  in precursor rows). Route 'loop' (B): X_m = A^-1 b_m, X_T = A^-1 B_T, S = T + P X_T,
  theta = S^-1 (b_T,m + P X_m), dx = X_m - X_T theta. With every reactivity
  coefficient exactly 0.0 the neutron kernel is noise_sim.kernel's,
  returned unchanged, and the temperatures solve T theta = b_T,m + P X_m.
* **Thermal flag (D7).** omega_T = sqrt(2 eps u^2/(dx_max L)), eps = 2e-2,
  dx_max the largest node length (the exponent omega^2 dx L/(2 u^2)
  of the single-pass upwind damping exp(-omega^2 dx L/(2 u^2)), the
  fractional amplitude loss, reaching eps); ``thermal_above_omega_res``
  for flowing systems with two or more nodes, None otherwise. A
  single-pass estimate: recirculation (r_T > 0) can exceed it near loop
  resonances.
* **Plant return (card P6b, D12).** ``ThermalModel(plant=PlantReturn(...))``
  replaces the pure-delay return r_T exp(-i omega tau_L) by E1's
  reference plant H_T(omega) (mixing pot, hot and cold legs, two-lump
  heat exchanger with a tube lump, secondary loop, radiator): the loop
  entry becomes -Wc/(w_0 M_f) H_T(omega); nothing else in the kernel
  changes. It needs loop_return_fraction_T = 0.0, a flowing system with
  a loop and tau_m + d1 + t11 + t12 + d2 = loop_time_s (within 1e-9 of
  it); frequency domain only (msrnoise.time_domain refuses it).
  plant=None (the default) leaves every path bit for bit.
* **Separate heat transport (card P7, D13).** ``ThermalModel(...,
  heat_speed_cm_s=u_h, heat_loop_time_s=tau_h)``, both or neither: the
  salt temperature rides its own speed and external loop time while the
  precursors keep the system's (u, loop_time_s): Wc = M_f u_h/L, the flow
  rates Wc/(w_j M_f), tau_L = tau_h in the thermal loop entry (and a
  plant's residence sum is checked against tau_h), and D7's omega_T takes
  u_h. Flowing systems with a loop only, no decay heat; msrnoise.time_domain
  and msrnoise.at_power refuse it. Both None (the default) leaves every
  path, array and record bit for bit.

* **Thermal window (card TASK-20261201-01 R4a2, D2).** ``ThermalModel(...,
  window_cm=(a, b))`` with the separate heat transport: the thermal nodes
  span [a, b] only (Wc = M_f heat_speed_cm_s/(b - a), weights over the
  window, omega_T from b - a); cells below a are attached to node 0 and
  cells above b to the last node for their salt only (R4a2f: their whole
  fission power is deposited in that node's salt, none in graphite; their
  graphite channel is zero and their salt channel reads that node's T).
  None (the default) leaves every path bit for bit; (0, L) equals the
  heat option alone.
* **Per-cell systems (card TASK-20261201-01 R4a1, D1).** A
  ``noise_sim.CellSystem`` takes kernel (routes A and B), thermal_block,
  augmented_block, thermal_omega_res and reactivity_coefficients: the open
  block is ``flowing.coupled_block_arrays`` of its per-cell arrays, and the
  power map, Pi0, the production channels (dnu_sigma_f,g,i = nu_sigma_f,g,i
  (alpha_s T_j + alpha_g Gamma_j)), the feedback forcing B_T and a mode's
  direct power term read each cell's critical nu_sigma_f and chi_prompt.
  DerivativeChannels, density_channels, SaltExpansion, VoidChannels, PressureMode and decay
  heat refuse it. Every
  NoiseSystem path is unchanged, bit for bit.

Units: K per unit mode amplitude for the temperatures, dP/P0 per unit
mode amplitude for the power; K is the noise_sim kernel's unit.
"""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import __version__ as _MSRNOISE_VERSION
from . import decay_heat as _dh
from . import density_void as _dv
from . import flowing, noise_sim, operators, perturbations, spectra
from .mesh import Mesh1D

THERMAL_EPS = 2e-2           # D7: the shipped flowing rtol
ROUTES = ('augmented', 'loop')
CHANNEL_NAMES = ('salt', 'graphite')
NODE_EDGE_RTOL = 1e-12       # node edges on cell faces within 1e-12 L
INLET_UNIT = 'K'
THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
               'OPENBLAS_CORETYPE')
SCALING = ('rate form: each salt row of node j divided by the node salt heat capacity '
           'w_j M_f (J/K), each graphite row by w_j M_g; temperatures in K, rows in K/s; '
           'the coupling rows carry -gamma P0/(w_j M_f) and -(1 - gamma) P0/(w_j M_g) '
           'times the node power fraction dP_j/P0; the inlet enters the first salt row '
           'with Wc/(w_0 M_f) per K')
POWER_DEFINITION = ('dP_j/P0 = (1/Pi0) sum_{i in N_j} sum_g [nu_sigma_f,g dphi_g,i + '
                    'dnu_sigma_f,g,i phi0_g,i] dx_i, Pi0 = sum_i sum_g nu_sigma_f,g '
                    'phi0_g,i dx_i (instantaneous fission power proportional to production; '
                    'no decay heat; the product dnu_sigma_f dphi dropped)')


# ---------------------------------------------------------------------------
# input checks
# ---------------------------------------------------------------------------

def _real(value, name: str) -> float:
    """A finite real number (bool and complex refused)."""
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
        raise ValueError(f'{name} must be a finite real number, got {value!r}')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite real number, got {value!r}') from None
    if not np.isfinite(v):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return v


def _check_omega(omega) -> float:
    w = _real(omega, 'omega')
    if w <= 0:
        raise ValueError(f'omega = {omega!r} rad/s: omega must be finite and > 0')
    return w


def _nodes_spec(nodes):
    """1 (the lumped core), 'cells', or a tuple of node edges in cm
    (finite, at least two, strictly increasing); placement on the mesh is
    checked against the system (_partition)."""
    if isinstance(nodes, str):
        if nodes == 'cells':
            return 'cells'
        raise ValueError(f"nodes must be 1, 'cells' or node edges in cm, got {nodes!r}")
    if isinstance(nodes, (bool, np.bool_)):
        raise ValueError(f"nodes must be 1, 'cells' or node edges in cm, got {nodes!r}")
    if isinstance(nodes, (int, np.integer)):
        if int(nodes) == 1:
            return 1
        raise ValueError(f"nodes must be 1, 'cells' or node edges in cm, got {nodes!r} "
                         '(an equal partition into several nodes is given by its edges)')
    try:
        e = np.asarray(nodes, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"nodes must be 1, 'cells' or node edges in cm, got {nodes!r}") from None
    if e.ndim != 1 or e.size < 2:
        raise ValueError("node edges must be a 1-D sequence of at least two positions "
                         "(cm), 0 = x_0 < ... < x_n = L; or use nodes=1 or 'cells'")
    if not np.all(np.isfinite(e)):
        raise ValueError('node edges must be finite')
    if np.any(np.diff(e) <= 0):
        raise ValueError(f'node edges must be strictly increasing, got {e.tolist()}')
    return tuple(float(v) for v in e)


# ---------------------------------------------------------------------------
# model objects
# ---------------------------------------------------------------------------

PLANT_RESIDENCE_RTOL = 1e-9  # D12: tau_m + d1 + t11 + t12 + d2 = loop_time_s within 1e-9 of it
PLANT_LUMPS = ('F1', 'F2', 'Th', 'S1', 'S2', 'R1', 'R2', 'ThR')
PLANT_EQUATIONS = (
    'D12 (E1 Eqs. (9)-(17), Fig. 6), s = i omega, core-outlet deviation 1: '
    'f_in = exp(-s d1)/(1 + s tau_m); '
    '(s + 1/t11 + hA11/(Wc t11)) F1 - hA11/(Wc t11) Th = f_in/t11; '
    '(s + 1/t12) F2 - (1/t12 - hA12/(Wc t12)) F1 - hA12/(Wc t12) Th = 0; '
    '(MC_T s + hA11 + hA12 + hA21 + hA22) Th - (hA11 + hA12) F1 - (hA21 + hA22) S1 = 0; '
    '(s + 1/t21 + hA21/(W2 t21)) S1 - hA21/(W2 t21) Th - exp(-s d4) R2/t21 = 0; '
    '(s + 1/t22) S2 - (1/t22 - hA22/(W2 t22)) S1 - hA22/(W2 t22) Th = 0; '
    '(s + 1/tr1 + hAr1/(W2 tr1)) R1 - hAr1/(W2 tr1) ThR - exp(-s d3) S2/tr1 = 0; '
    '(s + 1/tr2) R2 - (1/tr2 - hAr2/(W2 tr2)) R1 - hAr2/(W2 tr2) ThR = 0; '
    '(MC_R s + hAr1 + hAr2 + hA_air (1 - q)) ThR - (hAr1 + hAr2) R1 = 0, '
    'q = 1/(1 + 2 W_air/hA_air); H_T(omega) = exp(-s d2) F2; '
    'Wc the core heat-capacity rate M_f u/L')
PLANT_SOLVE = ('dense LAPACK solve of the smallest closed set of D12 rows that F2 depends on '
               '(F2 and every lump reached from it through a nonzero off-diagonal coefficient: '
               'e.g. F1, F2 alone when hA11 = hA12 = 0, F1, F2, Th when hA21 = hA22 = 0, and '
               'without ThR when hAr1 = hAr2 = 0); a lump outside that set does not enter H_T, '
               'is not driven by the core outlet and is returned as 0 (an uncoupled lump without '
               'heat removal would make the full system singular at DC)')
HEAT_TRANSPORT_CARD = 'card TASK-20261027-03 P7, D13'
WINDOW_CARD = 'card TASK-20261201-01 R4a2, D2'
WINDOW_ATTACHMENT = ('cells below window_cm[0] are attached to node 0 and cells above '
                     "window_cm[1] to the last node for their salt only: their whole fission "
                     "power (neutron part, the feedback's and a mode's direct parts) is deposited "
                     "in that node's salt at P0/(w_j M_f) per unit power fraction, no share in "
                     'graphite; their graphite channel is zero and their salt channel reads '
                     "that node's T (card TASK-20261201-01 R4a2f; a uniform salt dT gives "
                     'alpha_salt exactly, a uniform graphite dT the window part of alpha_graphite; '
                     'every fission watt is deposited)')
WINDOW_ATTACHED_DEPOSIT = 'salt: the whole fission power, no graphite share'
WINDOW_GRAPHITE_CHANNEL = 'window cells only'
HEAT_TRANSPORT_MODEL = ('separate heat transport (card TASK-20261027-03 P7, D13): the salt '
                        'temperature rides heat_speed_cm_s and the external loop time '
                        'heat_loop_time_s (Wc = M_f heat_speed_cm_s/L, flow rates Wc/(w_j M_f), '
                        'tau_L = heat_loop_time_s, omega_T from heat_speed_cm_s); the precursors '
                        "ride the system's u and loop_time_s")


def _pair(value, name: str) -> tuple[float, float]:
    """Two finite reals (a sequence of length 2)."""
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f'{name} must be a pair of finite real numbers, got {value!r}')
    try:
        items = list(value)
    except TypeError:
        raise ValueError(f'{name} must be a pair of finite real numbers, got {value!r}') from None
    if len(items) != 2:
        raise ValueError(f'{name} must have exactly 2 values, got {len(items)}')
    return (_real(items[0], f'{name}[0]'), _real(items[1], f'{name}[1]'))


def _closure(a: np.ndarray, start: int) -> list[int]:
    """Sorted indices reached from row ``start`` through nonzero
    off-diagonal entries of a (the unknowns that unknown depends on)."""
    seen, todo = {start}, [start]
    while todo:
        i = todo.pop()
        for j in np.flatnonzero(a[i] != 0):
            j = int(j)
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return sorted(seen)


@dataclass(frozen=True, eq=False)
class PlantReturn:
    """The frequency-dependent thermal loop return of E1's reference plant
    (card TASK-20261027-03 P6b, D12), SI, between the core outlet and the
    core inlet: mixing pot (tau_m), hot-leg delay (d1), a heat exchanger
    of two primary lumps (residences t11, t12), a tube lump (metal heat
    capacity MC_T) and two secondary lumps (t21, t22), the secondary loop
    (capacity rate W2, delays d3 to the radiator and d4 back), a radiator
    of two coolant lumps (tr1, tr2) and a metal lump (MC_R) cooled by air
    of negligible heat capacity (conductance hA_air, capacity rate W_air),
    and the cold-leg delay (d2). Each fluid lump is a well-stirred tank,
    the heat-transfer driving force taken at the first lump of each side.
    Primary lump capacity is Wc t1k, Wc the core's M_f u/L (supplied by
    the system); secondary and radiator coolant lump capacity W2 t.

    Fields: mixing_s tau_m >= 0; hot_leg_delay_s d1 >= 0; cold_leg_delay_s
    d2 >= 0; hx_primary_residence_s (t11, t12) > 0; hx_primary_hA_W_per_K
    (hA11, hA12) >= 0; hx_metal_capacity_J_per_K MC_T > 0;
    hx_secondary_hA_W_per_K (hA21, hA22) >= 0; hx_secondary_residence_s
    (t21, t22) > 0; secondary_capacity_rate_W_per_K W2 > 0;
    secondary_hot_delay_s d3 >= 0; secondary_cold_delay_s d4 >= 0;
    rad_coolant_residence_s (tr1, tr2) > 0; rad_coolant_hA_W_per_K
    (hAr1, hAr2) >= 0; rad_metal_capacity_J_per_K MC_R > 0;
    rad_air_hA_W_per_K hA_air >= 0; air_capacity_rate_W_per_K W_air > 0.
    Every value finite; a negative value, or a zero residence, metal
    capacity or capacity rate, is a ValueError naming it.

    With a plant on a ThermalModel (loop_return_fraction_T exactly 0.0)
    the thermal loop entry is -Wc/(w_0 M_f) H_T(omega) in place of
    -Wc/(w_0 M_f) r_T exp(-i omega tau_L); frequency domain only."""
    mixing_s: float
    hot_leg_delay_s: float
    cold_leg_delay_s: float
    hx_primary_residence_s: tuple
    hx_primary_hA_W_per_K: tuple
    hx_metal_capacity_J_per_K: float
    hx_secondary_hA_W_per_K: tuple
    hx_secondary_residence_s: tuple
    secondary_capacity_rate_W_per_K: float
    secondary_hot_delay_s: float
    secondary_cold_delay_s: float
    rad_coolant_residence_s: tuple
    rad_coolant_hA_W_per_K: tuple
    rad_metal_capacity_J_per_K: float
    rad_air_hA_W_per_K: float
    air_capacity_rate_W_per_K: float

    _SCALARS = ('mixing_s', 'hot_leg_delay_s', 'cold_leg_delay_s', 'hx_metal_capacity_J_per_K',
                'secondary_capacity_rate_W_per_K', 'secondary_hot_delay_s',
                'secondary_cold_delay_s', 'rad_metal_capacity_J_per_K', 'rad_air_hA_W_per_K',
                'air_capacity_rate_W_per_K')
    _PAIRS = ('hx_primary_residence_s', 'hx_primary_hA_W_per_K', 'hx_secondary_hA_W_per_K',
              'hx_secondary_residence_s', 'rad_coolant_residence_s', 'rad_coolant_hA_W_per_K')
    _POSITIVE = ('hx_primary_residence_s', 'hx_metal_capacity_J_per_K', 'hx_secondary_residence_s',
                 'secondary_capacity_rate_W_per_K', 'rad_coolant_residence_s',
                 'rad_metal_capacity_J_per_K', 'air_capacity_rate_W_per_K')

    def __post_init__(self):
        for name in self._SCALARS:
            object.__setattr__(self, name, _real(getattr(self, name), name))
        for name in self._PAIRS:
            object.__setattr__(self, name, _pair(getattr(self, name), name))
        for name in self._SCALARS+self._PAIRS:
            vals = getattr(self, name)
            for v in (vals if isinstance(vals, tuple) else (vals,)):
                if v < 0:
                    raise ValueError(f'{name} must be >= 0, got {vals!r}')
                if name in self._POSITIVE and v == 0:
                    kind = ('residence' if 'residence' in name else
                            'metal capacity' if 'capacity_J' in name else 'capacity rate')
                    raise ValueError(f'{name} must be > 0 (a zero {kind}), got {vals!r}')

    @property
    def residence_sum_s(self) -> float:
        """tau_m + d1 + t11 + t12 + d2 (s): the primary transit of the plant,
        which must equal the system's loop_time_s (D12)."""
        t11, t12 = self.hx_primary_residence_s
        return self.mixing_s+self.hot_leg_delay_s+t11+t12+self.cold_leg_delay_s

    @property
    def q(self) -> float:
        """q = 1/(1 + 2 W_air/hA_air) (E1 Eq. (16)); 0.0 when hA_air = 0
        (the air removes no heat; hA_air (1 - q) = 0 either way)."""
        ha = self.rad_air_hA_W_per_K
        if ha == 0:
            return 0.0
        return 1.0/(1.0+2.0*self.air_capacity_rate_W_per_K/ha)

    def _system(self, w: float, Wc: float) -> tuple[np.ndarray, np.ndarray]:
        """The D12 rows (8 x 8, unknowns PLANT_LUMPS) and right side at omega."""
        s = 1j*w
        tm, d1, d2 = self.mixing_s, self.hot_leg_delay_s, self.cold_leg_delay_s
        t11, t12 = self.hx_primary_residence_s
        h11, h12 = self.hx_primary_hA_W_per_K
        mct = self.hx_metal_capacity_J_per_K
        h21, h22 = self.hx_secondary_hA_W_per_K
        t21, t22 = self.hx_secondary_residence_s
        W2 = self.secondary_capacity_rate_W_per_K
        d3, d4 = self.secondary_hot_delay_s, self.secondary_cold_delay_s
        tr1, tr2 = self.rad_coolant_residence_s
        hr1, hr2 = self.rad_coolant_hA_W_per_K
        mcr = self.rad_metal_capacity_J_per_K
        hair = self.rad_air_hA_W_per_K
        F1, F2, Th, S1, S2, R1, R2, ThR = range(8)
        a = np.zeros((8, 8), dtype=complex)
        b = np.zeros(8, dtype=complex)
        f_in = np.exp(-s*d1)/(1.0+s*tm)                                  # Eq. (17), hot leg
        # Eq. (9)
        a[F1, F1] = s+1.0/t11+h11/(Wc*t11)
        a[F1, Th] = -h11/(Wc*t11)
        b[F1] = f_in/t11
        # Eq. (10): driving force Th - F1
        a[F2, F2] = s+1.0/t12
        a[F2, F1] = -(1.0/t12-h12/(Wc*t12))
        a[F2, Th] = -h12/(Wc*t12)
        # Eq. (11): tube metal
        a[Th, Th] = mct*s+h11+h12+h21+h22
        a[Th, F1] = -(h11+h12)
        a[Th, S1] = -(h21+h22)
        # Eq. (12): first secondary lump, fed by the radiator outlet after d4
        a[S1, S1] = s+1.0/t21+h21/(W2*t21)
        a[S1, Th] = -h21/(W2*t21)
        a[S1, R2] = -np.exp(-s*d4)/t21
        # Eq. (13): driving force Th - S1
        a[S2, S2] = s+1.0/t22
        a[S2, S1] = -(1.0/t22-h22/(W2*t22))
        a[S2, Th] = -h22/(W2*t22)
        # radiator coolant lumps, fed by the secondary outlet after d3
        a[R1, R1] = s+1.0/tr1+hr1/(W2*tr1)
        a[R1, ThR] = -hr1/(W2*tr1)
        a[R1, S2] = -np.exp(-s*d3)/tr1
        a[R2, R2] = s+1.0/tr2
        a[R2, R1] = -(1.0/tr2-hr2/(W2*tr2))
        a[R2, ThR] = -hr2/(W2*tr2)
        # radiator metal balance after substituting E1's Eq. (16); air of negligible heat capacity
        a[ThR, ThR] = mcr*s+hr1+hr2+hair*(1.0-self.q)
        a[ThR, R1] = -(hr1+hr2)
        return a, b

    def response(self, omega_rad_s, Wc_W_per_K) -> dict:
        """Every lump's deviation per unit core-outlet temperature deviation
        at omega (>= 0, rad/s; 0 is DC) for a core heat-capacity rate Wc
        (> 0, W/K), and H_T = exp(-i omega d2) F2. ValueError on a singular
        or non-finite solve."""
        w = _real(omega_rad_s, 'omega_rad_s')
        if w < 0:
            raise ValueError(f'omega_rad_s must be >= 0, got {omega_rad_s!r}')
        Wc = _real(Wc_W_per_K, 'Wc_W_per_K')
        if not Wc > 0:
            raise ValueError(f'Wc_W_per_K must be > 0, got {Wc_W_per_K!r}')
        a, b = self._system(w, Wc)
        keep = _closure(a, 1)
        x = np.zeros(8, dtype=complex)
        try:
            x[keep] = np.linalg.solve(a[np.ix_(keep, keep)], b[keep])
        except np.linalg.LinAlgError:
            raise ValueError(f'the plant return at omega = {w!r} rad/s is singular '
                             f'(D12 rows {[PLANT_LUMPS[k] for k in keep]})') from None
        H = np.exp(-1j*w*self.cold_leg_delay_s)*x[1]
        if not (np.all(np.isfinite(x)) and np.isfinite(H)):
            raise ValueError(f'the plant return H_T at omega = {w!r} rad/s is not finite '
                             f'({H!r})')
        out = {name: complex(v) for name, v in zip(PLANT_LUMPS, x)}
        out['H_T'] = complex(H)
        return out

    def transfer(self, omega_rad_s, Wc_W_per_K) -> complex:
        """H_T(omega): the core-inlet temperature deviation per unit
        core-outlet deviation (D12)."""
        return self.response(omega_rad_s, Wc_W_per_K)['H_T']

    def describe(self) -> dict:
        d = {k: (list(getattr(self, k)) if k in self._PAIRS else getattr(self, k))
             for k in self.__dataclass_fields__}
        d.update(model='D12: E1 reference plant (mixing pot, hot and cold legs, two-lump heat '
                       'exchanger with a tube lump, secondary loop, two-lump radiator with a '
                       'metal lump and air of negligible heat capacity)',
                 equations=PLANT_EQUATIONS, solve=PLANT_SOLVE,
                 residence_sum_s=self.residence_sum_s, q=self.q,
                 scope='frequency domain only (msrnoise.time_domain refuses a plant)')
        return d


@dataclass(frozen=True, eq=False)
class ThermalModel:
    """Thermal model of the core (D3): power_W the steady fission power P0
    (W, >= 0); salt_heat_capacity_J_per_K M_f, the salt heat capacity in
    the core (> 0; flowing: Wc = M_f u/L); graphite_heat_capacity_J_per_K
    M_g (> 0); conductance_W_per_K hA, salt-graphite (>= 0);
    salt_power_fraction gamma in [0, 1] (the rest is deposited in the
    graphite); loop_return_fraction_T r_T in [0, 1] (the fraction of the
    outlet temperature deviation that returns after the loop time;
    unused on an open inlet); sink_conductance_W_per_K K_s, required
    (> 0) on a stagnant system and refused on a flowing one; nodes: 1,
    'cells' or node edges in cm (D1); plant: a PlantReturn (card P6b,
    D12) or None (default: the pure-delay return r_T exp(-i omega
    tau_L)). A plant needs loop_return_fraction_T exactly 0.0, a flowing
    system with a loop, and tau_m + d1 + t11 + t12 + d2 = loop_time_s
    within 1e-9 loop_time_s; then the loop entry is -Wc/(w_0 M_f)
    H_T(omega). Frequency domain only (msrnoise.time_domain refuses
    it).

    heat_speed_cm_s, heat_loop_time_s (keyword only; card
    TASK-20261027-03 P7, D13): None (both, the default: the salt
    temperature rides the system's u and loop_time_s, every path as
    before) or both finite and > 0: the salt speed (cm/s) and the external
    loop time (s) that carry the salt temperature, and only it; the
    precursors keep the system's. Then Wc = M_f heat_speed_cm_s/L, tau_L =
    heat_loop_time_s, a plant's residence sum is checked against
    heat_loop_time_s, and D7's omega_T takes heat_speed_cm_s. Only one of
    the two set is a ValueError; so are a stagnant system, an open inlet
    and decay heat with them, and msrnoise.time_domain and
    msrnoise.at_power refuse them.

    window_cm (keyword only; card TASK-20261201-01 R4a2, D2): None (the
    default, every path as before) or (a, b), 0 <= a < b <= L, each on a
    cell face (within NODE_EDGE_RTOL L, checked against the system): the
    thermal nodes span [a, b] only (nodes 1, 'cells' = the cells inside
    [a, b], or edges a = x_0 < ... < x_n = b), weights w_j = l_j/sum_k
    l_k over the window, Wc = M_f heat_speed_cm_s/(b - a), the flow rates
    Wc/(w_j M_f), tau_L = heat_loop_time_s, and D7's omega_T takes b - a
    and the largest node length. Cells below a are attached to node 0,
    cells above b to the last node, for their salt only (WINDOW_ATTACHMENT;
    card R4a2f: no graphite outside the window). Requires the
    separate heat transport (heat_speed_cm_s and heat_loop_time_s set), so
    each of its refusals applies (stagnant, open inlet, decay heat,
    time_domain, at_power). (0, L) equals the heat option alone, bit for
    bit."""
    power_W: float
    salt_heat_capacity_J_per_K: float
    graphite_heat_capacity_J_per_K: float
    conductance_W_per_K: float
    salt_power_fraction: float
    loop_return_fraction_T: float = 0.0
    sink_conductance_W_per_K: float | None = None
    nodes: object = 1
    plant: PlantReturn | None = None
    heat_speed_cm_s: float | None = field(default=None, kw_only=True)
    heat_loop_time_s: float | None = field(default=None, kw_only=True)
    window_cm: tuple | None = field(default=None, kw_only=True)

    @property
    def separate_heat_transport(self) -> bool:
        """True when heat_speed_cm_s and heat_loop_time_s are set (card P7,
        D13): the salt temperature has its own speed and loop time."""
        return self.heat_speed_cm_s is not None

    def __post_init__(self):
        hs, hl = self.heat_speed_cm_s, self.heat_loop_time_s
        if (hs is None) != (hl is None):
            raise ValueError('heat_speed_cm_s and heat_loop_time_s are set together or not at '
                             f'all (card TASK-20261027-03 P7, D13), got heat_speed_cm_s = {hs!r}, '
                             f'heat_loop_time_s = {hl!r}')
        if hs is not None:
            hs = _real(hs, 'heat_speed_cm_s')
            hl = _real(hl, 'heat_loop_time_s')
            for name, v in (('heat_speed_cm_s', hs), ('heat_loop_time_s', hl)):
                if not v > 0:
                    raise ValueError(f'{name} must be finite and > 0 (card TASK-20261027-03 P7, '
                                     f'D13), got {v!r}')
            object.__setattr__(self, 'heat_speed_cm_s', hs)
            object.__setattr__(self, 'heat_loop_time_s', hl)
        if self.window_cm is not None:
            if hs is None:
                raise ValueError('window_cm needs the separate heat transport: set '
                                 'heat_speed_cm_s and heat_loop_time_s (' + WINDOW_CARD + ')')
            a, b = _pair(self.window_cm, 'window_cm')
            if not 0 <= a < b:
                raise ValueError(f'window_cm (a, b) must satisfy 0 <= a < b (cm), got '
                                 f'{self.window_cm!r} ({WINDOW_CARD})')
            object.__setattr__(self, 'window_cm', (a, b))
        p0 = _real(self.power_W, 'power_W')
        if p0 < 0:
            raise ValueError(f'power_W must be >= 0, got {p0!r}')
        mf = _real(self.salt_heat_capacity_J_per_K, 'salt_heat_capacity_J_per_K')
        mg = _real(self.graphite_heat_capacity_J_per_K, 'graphite_heat_capacity_J_per_K')
        for name, v in (('salt_heat_capacity_J_per_K', mf),
                        ('graphite_heat_capacity_J_per_K', mg)):
            if v <= 0:
                raise ValueError(f'{name} must be > 0, got {v!r}')
        ha = _real(self.conductance_W_per_K, 'conductance_W_per_K')
        if ha < 0:
            raise ValueError(f'conductance_W_per_K must be >= 0, got {ha!r}')
        gam = _real(self.salt_power_fraction, 'salt_power_fraction')
        if not 0 <= gam <= 1:
            raise ValueError(f'salt_power_fraction must lie in [0, 1], got {gam!r}')
        rt = _real(self.loop_return_fraction_T, 'loop_return_fraction_T')
        if not 0 <= rt <= 1:
            raise ValueError(f'loop_return_fraction_T must lie in [0, 1], got {rt!r}')
        ks = self.sink_conductance_W_per_K
        if ks is not None:
            ks = _real(ks, 'sink_conductance_W_per_K')
            if ks < 0:
                raise ValueError(f'sink_conductance_W_per_K must be >= 0, got {ks!r}')
        if self.plant is not None:
            if not isinstance(self.plant, PlantReturn):
                raise ValueError(f'plant must be a PlantReturn or None, got {self.plant!r}')
            if rt != 0.0:
                raise ValueError('a plant (PlantReturn) replaces the pure-delay return: '
                                 f'loop_return_fraction_T must be exactly 0.0, got {rt!r}')
        for name, v in (('power_W', p0), ('salt_heat_capacity_J_per_K', mf),
                        ('graphite_heat_capacity_J_per_K', mg),
                        ('conductance_W_per_K', ha), ('salt_power_fraction', gam),
                        ('loop_return_fraction_T', rt), ('sink_conductance_W_per_K', ks),
                        ('nodes', _nodes_spec(self.nodes))):
            object.__setattr__(self, name, v)

    def describe(self) -> dict:
        d = dict(power_W=self.power_W,
                 salt_heat_capacity_J_per_K=self.salt_heat_capacity_J_per_K,
                 graphite_heat_capacity_J_per_K=self.graphite_heat_capacity_J_per_K,
                 conductance_W_per_K=self.conductance_W_per_K,
                 salt_power_fraction=self.salt_power_fraction,
                 loop_return_fraction_T=self.loop_return_fraction_T,
                 sink_conductance_W_per_K=self.sink_conductance_W_per_K,
                 nodes=(list(self.nodes) if isinstance(self.nodes, tuple) else self.nodes),
                 model='D3: salt and graphite node temperatures, upwind salt '
                       'transport between nodes, loop as a pure delay with a '
                       'temperature return fraction')
        if self.plant is not None:          # no key without a plant: records unchanged
            d['plant'] = self.plant.describe()
            d['model'] = ('D3: salt and graphite node temperatures, upwind salt transport '
                          'between nodes; loop return H_T(omega) of the plant (D12)')
        if self.separate_heat_transport:    # no key without the option: records unchanged
            d['heat_speed_cm_s'] = self.heat_speed_cm_s
            d['heat_loop_time_s'] = self.heat_loop_time_s
            d['heat_transport'] = HEAT_TRANSPORT_MODEL
        if self.window_cm is not None:      # no key without a window: records unchanged
            d['window_cm'] = list(self.window_cm)
            d['window_attachment'] = WINDOW_ATTACHMENT
        return d


SALT_EFFECTS = ('salt_temperature', 'salt_temperature.spectral')   # card TASK-20261211-02 DV2


def _salt_effect(value) -> str:
    if not isinstance(value, str) or value not in SALT_EFFECTS:
        raise ValueError(f'salt_effect must be one of {SALT_EFFECTS} (card TASK-20261211-02 '
                         f'DV2: the salt coefficient is the total, or the non-density rest '
                         f'beside salt expansion), got {value!r}')
    return value


@dataclass(frozen=True, eq=False)
class ProductionChannels:
    """Production-form channels (D4, the default): in node j every group
    and cell has dnu_sigma_f,g = nu_sigma_f,g (alpha_salt T_j +
    alpha_graphite Gamma_j), dsigma_a = 0; alpha in 1/K (d rho/dT of a
    uniform temperature change). salt_effect (keyword-only; card
    TASK-20261211-02 DV2): the effect of the salt coefficient,
    'salt_temperature' (default, the total) or 'salt_temperature.spectral'
    (every salt-temperature effect but the expansion)."""
    alpha_salt_per_K: float
    alpha_graphite_per_K: float
    salt_effect: str = field(default='salt_temperature', kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, 'alpha_salt_per_K',
                           _real(self.alpha_salt_per_K, 'alpha_salt_per_K'))
        object.__setattr__(self, 'alpha_graphite_per_K',
                           _real(self.alpha_graphite_per_K, 'alpha_graphite_per_K'))
        _salt_effect(self.salt_effect)

    form = 'production'

    @property
    def is_zero(self) -> bool:
        return self.alpha_salt_per_K == 0.0 and self.alpha_graphite_per_K == 0.0

    @property
    def effects(self) -> tuple:
        """The effects carried (card TASK-20261211-02 DV2): salt_effect when
        alpha_salt != 0.0, graphite_temperature when alpha_graphite != 0.0."""
        return (((self.salt_effect,) if self.alpha_salt_per_K != 0.0 else ())
                + (('graphite_temperature',) if self.alpha_graphite_per_K != 0.0 else ()))

    def derivatives(self, system: noise_sim.NoiseSystem) -> tuple[np.ndarray, np.ndarray]:
        """(dsigma_a, dnu_sigma_f) per unit temperature: arrays (2, G),
        row 0 salt, row 1 graphite (1/(cm K)); on a noise_sim.CellSystem
        (card TASK-20261201-01 R4a1) per cell, (2, G, n), from each cell's
        critical nu_sigma_f."""
        if isinstance(system, noise_sim.CellSystem):
            nu = system.cell_values('nu_sigma_f')
            dnf = np.array([nu*self.alpha_salt_per_K, nu*self.alpha_graphite_per_K])
            return np.zeros((2, system.G, system.n)), dnf
        nu = system.group_values('nu_sigma_f')
        dnf = np.array([nu*self.alpha_salt_per_K, nu*self.alpha_graphite_per_K])
        return np.zeros((2, system.G)), dnf

    def describe(self) -> dict:
        d = dict(form='production', alpha_salt_per_K=self.alpha_salt_per_K,
                 alpha_graphite_per_K=self.alpha_graphite_per_K,
                 definition='dnu_sigma_f,g = nu_sigma_f,g (alpha_salt T + '
                            'alpha_graphite Gamma) in every group and cell of a node; '
                            'dsigma_a = 0')
        if self.salt_effect != 'salt_temperature':     # no key at the default: records unchanged
            d['salt_effect'] = self.salt_effect
        return d


def _per_group(value, G: int, name: str) -> np.ndarray:
    a = np.asarray(value)
    if np.iscomplexobj(a) or a.dtype == bool:
        raise ValueError(f'{name} must be real')
    try:
        a = np.array(a, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a real scalar or one value per group') from None
    if a.ndim == 0:
        a = np.full(G, float(a))
    if a.shape != (G,):
        raise ValueError(f'{name} has {a.size} values for G = {G} groups (a scalar for '
                         'every group or one value per group)')
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be finite')
    return a


@dataclass(frozen=True, eq=False)
class DerivativeChannels:
    """Derivative-form channels (D4, non-default): per group
    dsigma_a,g = a_s,g T + a_g,g Gamma and dnu_sigma_f,g = f_s,g T + f_g,g
    Gamma, in 1/(cm K); each a scalar (every group) or one value per group
    (checked against the system's group count when used). salt_effect
    (keyword-only; card TASK-20261211-02 DV2): the effect of the salt rows,
    as ProductionChannels'."""
    sigma_a_salt_per_cm_K: object = 0.0
    sigma_a_graphite_per_cm_K: object = 0.0
    nu_sigma_f_salt_per_cm_K: object = 0.0
    nu_sigma_f_graphite_per_cm_K: object = 0.0
    salt_effect: str = field(default='salt_temperature', kw_only=True)

    _KEYS = ('sigma_a_salt_per_cm_K', 'sigma_a_graphite_per_cm_K',
             'nu_sigma_f_salt_per_cm_K', 'nu_sigma_f_graphite_per_cm_K')

    def __post_init__(self):
        for k in self._KEYS:
            a = np.asarray(getattr(self, k))
            if np.iscomplexobj(a) or a.dtype == bool:
                raise ValueError(f'{k} must be real')
            try:
                a = np.array(a, dtype=float)
            except (TypeError, ValueError):
                raise ValueError(f'{k} must be a real scalar or one value per group') from None
            if a.ndim > 1 or a.size < 1 or not np.all(np.isfinite(a)):
                raise ValueError(f'{k} must be a finite scalar or a 1-D list (one value '
                                 'per group)')
            a.setflags(write=False)
            object.__setattr__(self, k, a)
        _salt_effect(self.salt_effect)

    form = 'derivative'

    @property
    def is_zero(self) -> bool:
        return all(not np.any(getattr(self, k) != 0.0) for k in self._KEYS)

    @property
    def effects(self) -> tuple:
        """The effects carried (card TASK-20261211-02 DV2): salt_effect when a
        salt row has a nonzero value, graphite_temperature when a graphite
        row has one."""
        salt = any(np.any(getattr(self, k) != 0.0) for k in self._KEYS[0::2])
        graphite = any(np.any(getattr(self, k) != 0.0) for k in self._KEYS[1::2])
        return (((self.salt_effect,) if salt else ())
                + (('graphite_temperature',) if graphite else ()))

    def derivatives(self, system: noise_sim.NoiseSystem) -> tuple[np.ndarray, np.ndarray]:
        noise_sim.refuse_cell_system(system, 'feedback.DerivativeChannels')
        G = system.G
        a = [_per_group(getattr(self, k), G, k) for k in self._KEYS]
        return np.array([a[0], a[1]]), np.array([a[2], a[3]])

    def describe(self) -> dict:
        d = {k: getattr(self, k).tolist() for k in self._KEYS}
        d.update(form='derivative',
                 definition='dsigma_a,g = a_s,g T + a_g,g Gamma, dnu_sigma_f,g = f_s,g T '
                            '+ f_g,g Gamma (1/(cm K)) in every cell of a node')
        if self.salt_effect != 'salt_temperature':     # no key at the default: records unchanged
            d['salt_effect'] = self.salt_effect
        return d


def density_channels(beta_V_per_K, shares, system: noise_sim.NoiseSystem) -> DerivativeChannels:
    """Derivative-form channels of salt thermal expansion (D4): a salt
    temperature rise dT lowers the salt density, dX_g = -beta_V s_X,g X_g
    dT for X in (sigma_a, nu_sigma_f), X_g the system's (critical) value
    and s_X,g the salt share of X_g in [0, 1] (scalar or one value per
    group). shares: a mapping with 'sigma_a' (required) and 'nu_sigma_f'
    (default 1.0); no graphite terms."""
    bv = _real(beta_V_per_K, 'beta_V_per_K')
    if not isinstance(shares, dict):
        raise ValueError("shares must be a dict with 'sigma_a' (required) and "
                         "'nu_sigma_f' (default 1.0)")
    unknown = set(shares)-{'sigma_a', 'nu_sigma_f'}
    if unknown:
        raise ValueError(f'unknown share keys {sorted(unknown)}: use sigma_a, nu_sigma_f')
    if 'sigma_a' not in shares:
        raise ValueError("shares['sigma_a'] is required (the salt share of sigma_a)")
    noise_sim.refuse_cell_system(system, 'feedback.density_channels')
    if not isinstance(system, noise_sim.NoiseSystem):
        raise ValueError('system must be a noise_sim.NoiseSystem')
    G = system.G
    out = {}
    for key in ('sigma_a', 'nu_sigma_f'):
        s = _per_group(shares.get(key, 1.0), G, f'shares[{key!r}]')
        if np.any(s < 0) or np.any(s > 1):
            raise ValueError(f'shares[{key!r}] must lie in [0, 1]')
        out[key] = -bv*s*system.group_values(key)
    return DerivativeChannels(sigma_a_salt_per_cm_K=out['sigma_a'],
                              nu_sigma_f_salt_per_cm_K=out['nu_sigma_f'])


@dataclass(frozen=True, eq=False)
class FeedbackModel:
    """A thermal model and its reactivity channels; decay_heat (card
    TASK-20261111-01 P4, D5): a msrnoise.decay_heat.DecayHeat or None (the
    default: no decay heat, every path unchanged)."""
    thermal: ThermalModel
    channels: object
    decay_heat: object = None

    def __post_init__(self):
        if not isinstance(self.thermal, ThermalModel):
            raise ValueError('thermal must be a ThermalModel')
        if not isinstance(self.channels, (ProductionChannels, DerivativeChannels,
                                          _dv.SaltExpansion, _dv.VoidChannels,
                                          _dv.ChannelSet)):
            raise ValueError('channels must be ProductionChannels, DerivativeChannels, '
                             'density_void.SaltExpansion, density_void.VoidChannels or '
                             'density_void.ChannelSet')
        if isinstance(self.channels, _dv.ChannelSet):   # rule A (card TASK-20261211-02 DV2)
            _dv.check_parts(self.channels.parts)
        if self.decay_heat is not None and not isinstance(self.decay_heat, _dh.DecayHeat):
            raise ValueError('decay_heat must be a msrnoise.decay_heat.DecayHeat or None, '
                             f'got {self.decay_heat!r}')
        if self.decay_heat is not None and self.thermal.separate_heat_transport:
            raise ValueError('decay heat with a separate heat transport (ThermalModel '
                             'heat_speed_cm_s, heat_loop_time_s) is refused: a salt-carried '
                             'family would need a choice of carrier speed and loop '
                             f'({HEAT_TRANSPORT_CARD})')

    @property
    def is_zero(self) -> bool:
        """True when every reactivity coefficient is exactly 0.0 (the zero
        short-circuit of kernel)."""
        return self.channels.is_zero

    @property
    def decay_heat_active(self) -> bool:
        """True when decay heat is set and some power_fraction is not 0.0."""
        return self.decay_heat is not None and not self.decay_heat.is_zero

    def describe(self) -> dict:
        d = dict(thermal=self.thermal.describe(), channels=self.channels.describe(),
                 is_zero=self.is_zero)
        if self.decay_heat is not None:     # no key without decay heat: records unchanged
            d['decay_heat'] = self.decay_heat.describe()
        return d


@dataclass(frozen=True, eq=False)
class InletTemperatureMode:
    """Inlet salt temperature deviation dT_in, 1 K per unit amplitude
    (flowing systems only); it enters the first salt node's row."""
    name: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('mode name must be a nonempty string')

    unit = INLET_UNIT
    advected = False
    effect = 'inlet_temperature'    # card TASK-20261211-02 DV2: a driver (rule C)
    role = 'driver'

    def describe(self) -> dict:
        return dict(name=self.name, amplitude_unit=INLET_UNIT,
                    amplitude_unit_text='inlet salt temperature deviation dT_in (K)',
                    terms=[], advected=False, kind='inlet_temperature',
                    definition='T_{-1} = r_T exp(-i omega tau_L) T_out + dT_in, dT_in = 1 K '
                               'per unit amplitude (flowing systems)')


def inlet_temperature_mode(name: str) -> InletTemperatureMode:
    return InletTemperatureMode(name)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def _check_system(system) -> None:
    if not isinstance(system, (noise_sim.NoiseSystem, noise_sim.CellSystem)):
        raise ValueError('system must be a noise_sim.NoiseSystem or a noise_sim.CellSystem')


def _cells(system) -> bool:
    """True for a per-cell system (noise_sim.CellSystem, card
    TASK-20261201-01 R4a1)."""
    return isinstance(system, noise_sim.CellSystem)


def _open_block_name(system) -> str:
    if system.kind == 'stagnant':
        return 'operators.noise_block'
    return 'flowing.coupled_block_arrays' if _cells(system) else 'flowing.coupled_block'


def _check_feedback(feedback) -> None:
    if not isinstance(feedback, FeedbackModel):
        raise ValueError('feedback must be a FeedbackModel')


def _partition(mesh: Mesh1D, nodes) -> dict:
    """node_of_cell (n,), edges_cm (n_T+1,), lengths_cm and weights (n_T,)."""
    n = mesh.n_cells
    dx = np.asarray(mesh.cell_widths, dtype=float)
    faces = np.concatenate([[0.0], np.cumsum(dx)])
    if nodes == 1:
        idx = np.array([0, n])
    elif nodes == 'cells':
        idx = np.arange(n+1)
    else:
        tol = NODE_EDGE_RTOL*mesh.length
        idx = []
        for e in nodes:
            k = int(np.argmin(np.abs(faces-e)))
            if abs(faces[k]-e) > tol:
                raise ValueError(f'node edge {e!r} cm is not on a cell face (within '
                                 f'{NODE_EDGE_RTOL:g} L)')
            idx.append(k)
        idx = np.array(idx)
        if idx[0] != 0 or idx[-1] != n:
            raise ValueError(f'node edges must start at 0 and end at L = {mesh.length} cm, '
                             f'got {list(nodes)}')
        if np.any(np.diff(idx) <= 0):
            raise ValueError(f'node edges must be strictly increasing on distinct cell faces, '
                             f'got {list(nodes)}')
    counts = np.diff(idx)
    node = np.repeat(np.arange(counts.size), counts)
    lengths = np.bincount(node, weights=dx, minlength=counts.size)
    weights = lengths/lengths.sum()
    return dict(node_of_cell=node, face_index=idx, edges_cm=faces[idx], lengths_cm=lengths,
                weights=weights, n_nodes=int(counts.size))


def _face_index(faces: np.ndarray, x: float, tol: float, what: str) -> int:
    k = int(np.argmin(np.abs(faces-x)))
    if abs(faces[k]-x) > tol:
        raise ValueError(f'{what} {x!r} cm is not on a cell face (within {NODE_EDGE_RTOL:g} L)')
    return k


def _partition_window(mesh: Mesh1D, nodes, window) -> dict:
    """_partition on the thermal window [a, b] (card TASK-20261201-01 R4a2,
    D2): the nodes cover the cells inside [a, b] (nodes 1, 'cells' or edges
    from a to b on cell faces), lengths and weights over those cells; cells
    below a carry node 0, cells above b the last node (node_of_cell). Adds
    window_cm, window_length_cm (b - a), window_face_index and the counts
    of attached cells."""
    n = mesh.n_cells
    dx = np.asarray(mesh.cell_widths, dtype=float)
    faces = np.concatenate([[0.0], np.cumsum(dx)])
    L = float(mesh.length)
    a, b = window
    if not 0 <= a < b <= L:
        raise ValueError(f'window_cm (a, b) = ({a!r}, {b!r}) must satisfy 0 <= a < b <= L = {L} '
                         f'cm ({WINDOW_CARD})')
    tol = NODE_EDGE_RTOL*mesh.length
    ia = _face_index(faces, a, tol, 'window edge')
    ib = _face_index(faces, b, tol, 'window edge')
    if ib <= ia:
        raise ValueError(f'window_cm ({a!r}, {b!r}) holds no cell ({WINDOW_CARD})')
    if nodes == 1:
        idx = np.array([ia, ib])
    elif nodes == 'cells':
        idx = np.arange(ia, ib+1)
    else:
        idx = np.array([_face_index(faces, e, tol, 'node edge') for e in nodes])
        if idx[0] != ia or idx[-1] != ib:
            raise ValueError(f'node edges must start at the window start a = {a!r} cm and end at '
                             f'its end b = {b!r} cm, got {list(nodes)} ({WINDOW_CARD})')
        if np.any(np.diff(idx) <= 0):
            raise ValueError(f'node edges must be strictly increasing on distinct cell faces, '
                             f'got {list(nodes)}')
    counts = np.diff(idx)
    inside = np.repeat(np.arange(counts.size), counts)
    node = np.concatenate([np.zeros(ia, dtype=inside.dtype), inside,
                           np.full(n-ib, counts.size-1, dtype=inside.dtype)])
    lengths = np.bincount(inside, weights=dx[ia:ib], minlength=counts.size)
    weights = lengths/lengths.sum()
    return dict(node_of_cell=node, face_index=idx, edges_cm=faces[idx], lengths_cm=lengths,
                weights=weights, n_nodes=int(counts.size), window_cm=(a, b),
                window_length_cm=b-a, window_face_index=(ia, ib), cells_attached_below=ia,
                cells_attached_above=n-ib)


def _thermal_partition(mesh: Mesh1D, thermal) -> dict:
    """The node partition of a thermal model: _partition (unchanged) without
    a window, _partition_window with one."""
    if thermal.window_cm is None:
        return _partition(mesh, thermal.nodes)
    return _partition_window(mesh, thermal.nodes, thermal.window_cm)


def _window_cell_mask(part: dict, n: int):
    """The window cells of a thermal window with attached cells (card
    TASK-20261201-01 R4a2f): float (n,), 1.0 on the cells inside [a, b],
    0.0 on the attached ones; None without a window or when no cell is
    attached ((0, L): the heat option's arithmetic alone)."""
    if 'window_face_index' not in part:
        return None
    ia, ib = part['window_face_index']
    if ia == 0 and ib == n:
        return None
    mask = np.zeros(n)
    mask[ia:ib] = 1.0
    return mask


def _node_sum(node: np.ndarray, n_nodes: int, values: np.ndarray) -> np.ndarray:
    """Sum of per-cell values (real or complex) over each node."""
    v = np.asarray(values)
    if np.iscomplexobj(v):
        return (np.bincount(node, weights=v.real, minlength=n_nodes)
                + 1j*np.bincount(node, weights=v.imag, minlength=n_nodes))
    return np.bincount(node, weights=v, minlength=n_nodes)


def _check_heat_transport(system, feedback) -> bool:
    """The refusals of the separate heat transport (card P7, D13) on a
    system; True when the option is set (decay heat with it is refused by
    FeedbackModel)."""
    if not feedback.thermal.separate_heat_transport:
        return False
    if system.kind != 'flowing':
        raise ValueError('a separate heat transport (ThermalModel heat_speed_cm_s, '
                         'heat_loop_time_s) needs a flowing system with a loop: a stagnant '
                         f'system has no salt flow ({HEAT_TRANSPORT_CARD})')
    if system.loop_time_s is None:
        raise ValueError('a separate heat transport (ThermalModel heat_speed_cm_s, '
                         'heat_loop_time_s) needs a loop: the system has an open inlet '
                         f'(loop_time_s None) ({HEAT_TRANSPORT_CARD})')
    return True


def _setup(system, feedback) -> dict:
    """The omega-independent parts of the closed loop."""
    _check_system(system)
    _check_feedback(feedback)
    th = feedback.thermal
    flowing_sys = system.kind == 'flowing'
    heat = _check_heat_transport(system, feedback)
    plant = th.plant
    if plant is not None:
        if not flowing_sys:
            raise ValueError('a plant (PlantReturn) needs a flowing system with a loop: a '
                             'stagnant system has no loop')
        if system.loop_time_s is None:
            raise ValueError('a plant (PlantReturn) needs a loop: the system has an open '
                             'inlet (loop_time_s None)')
        rs = plant.residence_sum_s
        if heat:
            tau = float(th.heat_loop_time_s)
            if abs(rs-tau) > PLANT_RESIDENCE_RTOL*tau:
                raise ValueError(f'the plant residence sum tau_m + d1 + t11 + t12 + d2 = {rs!r} '
                                 f's differs from heat_loop_time_s = {tau!r} s by more than '
                                 f'{PLANT_RESIDENCE_RTOL:g} heat_loop_time_s (the salt '
                                 'temperature rides the heat loop; the precursors keep the '
                                 f'system loop_time_s) ({HEAT_TRANSPORT_CARD})')
        else:
            tau = float(system.loop_time_s)
            if abs(rs-tau) > PLANT_RESIDENCE_RTOL*tau:
                raise ValueError(f'the plant residence sum tau_m + d1 + t11 + t12 + d2 = {rs!r} '
                                 f's differs from the system loop_time_s = {tau!r} s by more '
                                 f'than {PLANT_RESIDENCE_RTOL:g} loop_time_s (the salt '
                                 'temperature and the precursors ride one primary transit)')
    if flowing_sys:
        if th.sink_conductance_W_per_K is not None:
            raise ValueError('sink_conductance_W_per_K is for a stagnant system: the flowing '
                             'thermal model (D3) removes heat by the salt flow, no sink term')
    else:
        if th.sink_conductance_W_per_K is None or not th.sink_conductance_W_per_K > 0:
            raise ValueError('a stagnant system needs sink_conductance_W_per_K > 0 (the '
                             'sink to a coolant held at its steady temperature)')
    if feedback.decay_heat is not None:
        if _cells(system):
            raise ValueError('decay heat (FeedbackModel.decay_heat) on a per-cell system '
                             f'(noise_sim.CellSystem) is refused ({noise_sim.CELL_SYSTEM_CARD})')
        _dh.check_system(system, feedback.decay_heat)
    mesh = system.mesh
    part = _thermal_partition(mesh, th)
    nT, node = part['n_nodes'], part['node_of_cell']
    G, n, C = system.G, system.n, system.C
    N = n*(G+C)
    dx = np.asarray(mesh.cell_widths, dtype=float)
    phi0 = system.phi0
    if _cells(system):                  # card TASK-20261201-01 R4a1: per-cell (G, n)
        nu = nu_c = system.cell_values('nu_sigma_f')
    else:
        nu = system.group_values('nu_sigma_f')
        nu_c = nu[:, None]
    prod_cells = (nu_c*phi0*dx[None, :]).sum(axis=0)               # (n,)
    Pi0 = float(prod_cells.sum())
    if not Pi0 > 0:
        raise ValueError(f'the steady production Pi0 = {Pi0!r} is not positive')
    dsa, dnf = feedback.channels.derivatives(system)                # (2, G) each; cells (2, G, n)
    # card TASK-20261201-01 R4a2f: with attached cells the graphite channel acts on the
    # window cells only (mask; None without attached cells: the arithmetic below unchanged)
    mask = _window_cell_mask(part, n)
    if mask is not None and _cells(system):
        dsa, dnf = dsa.copy(), dnf.copy()
        dsa[1] = dsa[1]*mask[None, :]
        dnf[1] = dnf[1]*mask[None, :]
    dnf_c = dnf if _cells(system) else dnf[:, :, None]
    # node power map P (n_T x N): dP_j/P0 per unit dx (phi entries only)
    rows = np.tile(node, G)
    cols = np.arange(G*n)
    vals = (nu_c*dx[None, :]/Pi0).ravel()
    keep = vals != 0
    Pmat = sp.csc_matrix((vals[keep], (rows[keep], cols[keep])), shape=(nT, N))
    pkeep = keep
    # direct feedback power fraction per K, e[c, j]
    if mask is None:
        e = np.array([_node_sum(node, nT, (dnf_c[c]*phi0*dx[None, :]).sum(axis=0)/Pi0)
                      for c in range(2)])
    else:
        # R4a2f: per cell, the graphite part of the window cells only; split into the
        # window cells' part (deposited by gamma) and the attached cells' (salt only)
        d_cells = np.array([(dnf_c[c]*(mask[None, :] if c == 1 and not _cells(system) else 1.0)
                             * phi0*dx[None, :]).sum(axis=0)/Pi0 for c in range(2)])
        e = np.array([_node_sum(node, nT, d_cells[c]) for c in range(2)])
        e_window = np.array([_node_sum(node, nT, d_cells[c]*mask) for c in range(2)])
        e_attached = np.array([_node_sum(node, nT, d_cells[c]*(1.0-mask)) for c in range(2)])
    pi = _node_sum(node, nT, prod_cells/Pi0)
    # B_T (N x 2 n_T): minus the forcing of the feedback's cross-section change
    bt_r, bt_c, bt_v = [], [], []
    ones = np.ones(n)
    cell = np.arange(n)
    for c in range(2):
        col = c*nT+node
        # R4a2f: the graphite channel's shape is the window mask (zero in attached rows)
        shape = mask if (mask is not None and c == 1) else ones
        neut = np.zeros((G, n), dtype=complex)
        prec = None
        if np.any(dnf[c] != 0):
            if _cells(system):
                b_n, b_c = noise_sim._fission_forcing_cells(phi0, shape, dnf[c],
                                                            system.precursors,
                                                            system.chi_prompt)
            else:
                b_n, b_c = perturbations.fission_forcing(phi0, shape, dnf[c], system.precursors,
                                                         group=None,
                                                         chi_prompt=system.chi_prompt)
            neut = neut-b_n
            prec = -b_c
        # a CellSystem takes production channels only (dsa = 0; DerivativeChannels refuse
        # it, card TASK-20261201-01 R4a1): no absorption term on the per-cell path
        if not _cells(system):
            for g in np.flatnonzero(dsa[c]):
                neut[g] = neut[g]-perturbations.absorption_source(phi0, shape, dsa[c, g],
                                                                  int(g))[g]
        for g in range(G):
            bt_r.append(g*n+cell)
            bt_c.append(col)
            bt_v.append(neut[g])
        if prec is not None:
            for k in range(C):
                bt_r.append(G*n+k*n+cell)
                bt_c.append(col)
                bt_v.append(prec[k])
    # card TASK-20261211-02 DV1, D3: salt expansion's leakage and removal parts (salt
    # columns, neutron rows only; None for the other channel classes: arithmetic unchanged)
    # DV2: a ChannelSet's expansion parts summed in part order
    dD = dS = None
    exp = _dv.expansion_derivatives(feedback.channels, system)
    if exp is not None:
        dD, dS = exp                                                # (2, G), (2, G, G)
        if np.any(dD[0] != 0):
            Dg = _dv.diffusion_coefficients(system)
            for g in np.flatnonzero(dD[0]):
                r_, j_, v_ = _dv.leakage_columns(mesh, np.full(n, Dg[g]), float(dD[0, g]),
                                                 phi0[g], node, system.faces[0],
                                                 system.faces[1])
                bt_r.append(g*n+r_)
                bt_c.append(j_)
                bt_v.append(v_.astype(complex))
        for g in range(G):
            for h in range(G):
                if g != h and dS[0, g, h] != 0:
                    # minus RemovalTerm's forcing: +dS phi0_h on row h, -dS phi0_h on row g
                    v_ = dS[0, g, h]*phi0[h]
                    bt_r += [h*n+cell, g*n+cell]
                    bt_c += [node, node]
                    bt_v += [v_.astype(complex), (-v_).astype(complex)]
    if bt_v:
        r_, c_, v_ = (np.concatenate(bt_r), np.concatenate(bt_c), np.concatenate(bt_v))
        keep = v_ != 0
        B_T = sp.csc_matrix((v_[keep], (r_[keep], c_[keep])), shape=(N, 2*nT), dtype=complex)
    else:
        B_T = sp.csc_matrix((N, 2*nT), dtype=complex)
    # rates (1/s) of the rate-form rows
    w = part['weights']
    P0, Mf, Mg = th.power_W, th.salt_heat_capacity_J_per_K, th.graphite_heat_capacity_J_per_K
    hA, gam = th.conductance_W_per_K, th.salt_power_fraction
    # card R4a2, D2: the window's length b - a (L without a window)
    L = float(mesh.length) if th.window_cm is None else float(part['window_length_cm'])
    u_heat = th.heat_speed_cm_s if heat else system.u    # card P7, D13: the heat speed
    Wc = Mf*u_heat/L if flowing_sys else 0.0
    rates = dict(
        flow=(Wc/(w*Mf) if flowing_sys else np.zeros(nT)),
        exchange_salt=hA/Mf, exchange_graphite=hA/Mg,
        sink=(th.sink_conductance_W_per_K/Mf if not flowing_sys else 0.0),
        power_salt=gam*P0/(w*Mf), power_graphite=(1.0-gam)*P0/(w*Mg))
    loop = flowing_sys and system.loop_time_s is not None
    extra = {}
    if mask is None:
        coupling = sp.vstack([sp.diags(-rates['power_salt'], 0, format='csc')@Pmat,
                              sp.diags(-rates['power_graphite'], 0, format='csc')@Pmat],
                             format='csc')
    else:
        # card R4a2f: the window cells' power split by gamma as before; the attached cells'
        # whole power in their end node's salt, at P0/(w_j M_f), none in graphite
        inside = np.tile(mask, G) != 0
        kw, ka = pkeep & inside, pkeep & ~inside
        P_w = sp.csc_matrix((vals[kw], (rows[kw], cols[kw])), shape=(nT, N))
        P_a = sp.csc_matrix((vals[ka], (rows[ka], cols[ka])), shape=(nT, N))
        rate_att = P0/(w*Mf)
        coupling = sp.vstack([sp.diags(-rates['power_salt'], 0, format='csc')@P_w
                              + sp.diags(-rate_att, 0, format='csc')@P_a,
                              sp.diags(-rates['power_graphite'], 0, format='csc')@P_w],
                             format='csc')
        extra = dict(e_window=e_window,
                     attached=dict(mask=mask, rate_salt=rate_att, e=e_attached))
    return dict(system=system, feedback=feedback, partition=part, n_nodes=nT, N=N, G=G,
                n=n, C=C, Pi0=Pi0, dsa=dsa, dnf=dnf, dD=dD, dS=dS, Pmat=Pmat, e=e,
                node_power_fraction=pi,
                B_T=B_T, coupling=coupling, rates=rates, Wc=Wc, loop=loop,
                tau_L=((float(th.heat_loop_time_s) if heat else float(system.loop_time_s))
                       if loop else None),
                r_T=(th.loop_return_fraction_T if loop else None), flowing=flowing_sys,
                plant=plant, **extra,
                **({} if th.window_cm is None else
                   dict(window=_window_record(part, prod_cells/Pi0))))


def _window_record(part: dict, cell_fraction: np.ndarray) -> dict:
    """The derived record of a thermal window (card TASK-20261201-01 R4a2,
    D2): its length, the attached cell counts and the steady fission-power
    fractions of the attached cells below and above; R4a2f adds the
    attached cells' deposit, the graphite channel's extent and the count of
    cells with a graphite channel."""
    ia, ib = part['window_face_index']
    return dict(window_cm=list(part['window_cm']), window_length_cm=part['window_length_cm'],
                cells_attached_below=int(part['cells_attached_below']),
                cells_attached_above=int(part['cells_attached_above']),
                power_fraction_attached_below=float(cell_fraction[:ia].sum()),
                power_fraction_attached_above=float(cell_fraction[ib:].sum()),
                attachment=WINDOW_ATTACHMENT, attached_deposit=WINDOW_ATTACHED_DEPOSIT,
                graphite_channel=WINDOW_GRAPHITE_CHANNEL, cells_with_graphite=int(ib-ia))


def _thermal_loop_value(st: dict, w: float) -> complex:
    """The thermal loop entry at (first salt row, last salt column), rate
    form: -Wc/(w_0 M_f) r_T exp(-i omega tau_L) (shared with
    msrnoise.time_domain, card P3 D8), or with a plant (card P6b, D12)
    -Wc/(w_0 M_f) H_T(omega) (time_domain refuses a plant)."""
    if st['plant'] is not None:
        H = st['plant'].transfer(w, st['Wc'])
    else:
        H = st['r_T']*np.exp(-1j*w*st['tau_L'])
    return -st['rates']['flow'][0]*H


def _thermal_matrix(st: dict, w: float, *, loop_omega: float | None = None,
                    include_loop: bool = True) -> sp.csc_matrix:
    """T(omega), 2 n_T x 2 n_T, rate form (D3 with the feedback's direct
    power term). loop_omega: the frequency of the loop entry (default
    omega; msrnoise.time_domain's discrete kernel puts the loop at the true
    omega and the rest at the warped one); include_loop=False leaves the
    loop entry out (the time-domain step matrix, card P3 D8)."""
    # card R4a2f: with attached cells e_window is split by gamma, and the attached cells'
    # salt-channel power (their graphite channel is zero) goes to the end nodes' salt
    nT, r, e = st['n_nodes'], st['rates'], st.get('e_window', st['e'])
    s = 1j*w
    j = np.arange(nT)
    gf, gg = r['power_salt'], r['power_graphite']
    hf, hg = r['exchange_salt'], r['exchange_graphite']
    if st['flowing']:
        diag_T = s+r['flow']+hf-gf*e[0]
    else:
        diag_T = s+r['sink']+hf-gf*e[0]
    att = st.get('attached')
    if att is not None:
        diag_T = diag_T-att['rate_salt']*att['e'][0]
    rows = [j, j, nT+j, nT+j]
    cols = [j, nT+j, nT+j, j]
    vals = [diag_T, -hf-gf*e[1], s+hg-gg*e[1], -hg-gg*e[0]]
    if st['flowing'] and nT > 1:
        rows.append(j[1:])
        cols.append(j[:-1])
        vals.append(-r['flow'][1:])
    if st['loop'] and include_loop:
        rows.append(np.array([0]))
        cols.append(np.array([nT-1]))
        vals.append(np.array([_thermal_loop_value(st, w if loop_omega is None
                                                  else loop_omega)]))
    vals = [np.asarray(v, dtype=complex)*np.ones(np.size(rr)) for v, rr in zip(vals, rows)]
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(2*nT, 2*nT), dtype=complex)


def _open_block(system, w: float) -> sp.csc_matrix:
    if _cells(system):                  # card TASK-20261201-01 R4a1: the per-cell block
        return sp.csc_matrix(system.block(w), dtype=complex)
    if system.kind == 'stagnant':
        return sp.csc_matrix(operators.noise_block(system.mesh, system.medium,
                                                   system.precursors, w), dtype=complex)
    return sp.csc_matrix(flowing.coupled_block(system.mesh, system.medium, system.precursors,
                                               w, system.loop_time_s, system.return_fraction,
                                               left=system.faces[0], right=system.faces[1]),
                         dtype=complex)


def _augmented(st: dict, w: float) -> tuple[sp.csc_matrix, sp.csc_matrix, sp.csc_matrix]:
    A = _open_block(st['system'], w)
    T = _thermal_matrix(st, w)
    Z = sp.bmat([[A, st['B_T']], [st['coupling'], T]], format='csc')
    return sp.csc_matrix(Z, dtype=complex), A, T


def _direct_power(st: dict, mode, w: float, cell_mask=None) -> np.ndarray:
    """dm_j: the mode's direct power fraction per node, (1/Pi0) sum_{i in
    N_j} sum_g dnu_sigma_f,g,i phi0_g,i dx_i of its fission terms (complex
    for complex shapes); zero for other terms and the inlet mode.
    cell_mask (n,): the sum over the cells it marks only (card R4a2f: the
    window cells or the attached ones)."""
    system = st['system']
    nT = st['n_nodes']
    out = np.zeros(nT, dtype=complex)
    if isinstance(mode, InletTemperatureMode):
        return out
    if isinstance(mode, _dv.PressureMode):
        # card TASK-20261211-02 DV3, D5: the uniform fission part of the pressure mode
        cells = _pressure_power_cells(st, mode)
        if cell_mask is not None:
            cells = cells*cell_mask
        return out+_node_sum(st['partition']['node_of_cell'], nT, cells)
    G = system.G
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    for t in mode.terms:
        if t.kind != 'fission':
            continue
        wg = noise_sim._weights(t.groups, G, f'{t.kind} term')
        shape = t.shape.cell_values(system, w)
        if _cells(system):              # card TASK-20261201-01 R4a1: per-cell nu_sigma_f
            scale = (system.cell_values('nu_sigma_f') if t.unit == noise_sim.RELATIVE
                     else np.ones((G, system.n)))
            delta = t.coefficient*wg[:, None]*scale
        else:
            scale = (system.group_values('nu_sigma_f') if t.unit == noise_sim.RELATIVE
                     else np.ones(G))
            delta = t.coefficient*wg*scale
        delta_c = delta if _cells(system) else delta[:, None]
        cells = (delta_c*system.phi0).sum(axis=0)*shape*dx/st['Pi0']
        if cell_mask is not None:
            cells = cells*cell_mask
        out = out+_node_sum(st['partition']['node_of_cell'], nT, cells)
    return out


def _rhs(st: dict, mode, w: float) -> tuple[np.ndarray, np.ndarray]:
    """(b_m (N,), b_T,m (2 n_T,)) of a mode at omega."""
    N, G, n, nT = st['N'], st['G'], st['n'], st['n_nodes']
    b = np.zeros(N, dtype=complex)
    bT = np.zeros(2*nT, dtype=complex)
    if isinstance(mode, InletTemperatureMode):
        bT[0] = st['rates']['flow'][0]
        return b, bT
    b_n, b_c = mode.forcing(st['system'], w)
    b[:G*n] = np.asarray(b_n).ravel()
    if b_c is not None:
        b[G*n:] = np.asarray(b_c).ravel()
    att = st.get('attached')
    if att is None:
        dm = _direct_power(st, mode, w)
        bT[:nT] = st['rates']['power_salt']*dm
        bT[nT:] = st['rates']['power_graphite']*dm
        return b, bT
    # card R4a2f: the window cells' direct power split by gamma, the attached cells'
    # whole direct power in their end node's salt
    dm_w = _direct_power(st, mode, w, cell_mask=att['mask'])
    dm_a = _direct_power(st, mode, w, cell_mask=1.0-att['mask'])
    bT[:nT] = st['rates']['power_salt']*dm_w+att['rate_salt']*dm_a
    bT[nT:] = st['rates']['power_graphite']*dm_w
    return b, bT


def _pressure_power_cells(st: dict, mode) -> np.ndarray:
    """The direct fission-power fraction per cell of a density_void.
    PressureMode (card TASK-20261211-02 DV3, D5): (1/Pi0) sum_g dnu_sigma_f,g
    phi0_g,i dx_i, dnu_sigma_f the uniform change per unit dP/P0 (complex
    dtype, as a fission term's)."""
    system = st['system']
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    dnf = mode.fission_derivative(system)
    return ((dnf[:, None]*system.phi0).sum(axis=0)*dx/st['Pi0']).astype(complex)


def _direct_power_cells(st: dict, mode, w: float) -> np.ndarray:
    """dm_i (n,): the mode's direct fission-power fraction per cell (the
    per-cell form of _direct_power; decay heat, card TASK-20261111-01 P4)."""
    system = st['system']
    out = np.zeros(system.n, dtype=complex)
    if isinstance(mode, InletTemperatureMode):
        return out
    if isinstance(mode, _dv.PressureMode):      # card TASK-20261211-02 DV3
        return out+_pressure_power_cells(st, mode)
    G = system.G
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    for t in mode.terms:
        if t.kind != 'fission':
            continue
        wg = noise_sim._weights(t.groups, G, f'{t.kind} term')
        shape = t.shape.cell_values(system, w)
        if _cells(system):              # card TASK-20261201-01 R4a1: per-cell nu_sigma_f
            scale = (system.cell_values('nu_sigma_f') if t.unit == noise_sim.RELATIVE
                     else np.ones((G, system.n)))
            delta = t.coefficient*wg[:, None]*scale
        else:
            scale = (system.group_values('nu_sigma_f') if t.unit == noise_sim.RELATIVE
                     else np.ones(G))
            delta = t.coefficient*wg*scale
        delta_c = delta if _cells(system) else delta[:, None]
        out = out+(delta_c*system.phi0).sum(axis=0)*shape*dx/st['Pi0']
    return out


def _rhs_parts(st: dict, mode, w: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(b_m (N,), the inlet row (2 n_T,), dm (n,) per cell) of a mode at
    omega (decay heat: the thermal right side is built from dm by the
    decay-heat block)."""
    N, G, n, nT = st['N'], st['G'], st['n'], st['n_nodes']
    b = np.zeros(N, dtype=complex)
    bT = np.zeros(2*nT, dtype=complex)
    if isinstance(mode, InletTemperatureMode):
        bT[0] = st['rates']['flow'][0]
        return b, bT, np.zeros(n, dtype=complex)
    b_n, b_c = mode.forcing(st['system'], w)
    b[:G*n] = np.asarray(b_n).ravel()
    if b_c is not None:
        b[G*n:] = np.asarray(b_c).ravel()
    return b, bT, _direct_power_cells(st, mode, w)


def _bare_thermal(st: dict, w: float) -> sp.csc_matrix:
    """The thermal rows without the feedback's direct power term (the
    decay-heat block adds it through the deposition map)."""
    if 'attached' not in st:
        return _thermal_matrix(dict(st, e=np.zeros_like(st['e'])), w)
    att = dict(st['attached'], e=np.zeros_like(st['attached']['e']))
    return _thermal_matrix(dict(st, e=np.zeros_like(st['e']),
                                e_window=np.zeros_like(st['e_window']), attached=att), w)


def _decay_setup(st: dict) -> dict:
    """The decay-heat parts of the closed loop on the system (D5): the
    per-cell maps from the system's nu_sigma_f and phi0, and the steady
    deposition of the system's own fission-power distribution."""
    system, model = st['system'], st['feedback']
    n = system.n
    nu = system.group_values('nu_sigma_f')
    ds = _dh.kernel_setup(system, model.decay_heat,
                          nu=np.repeat(np.asarray(nu, dtype=float)[:, None], n, axis=1),
                          phi0=system.phi0, dnf=st['dnf'], Pi0=st['Pi0'],
                          partition=st['partition'], thermal=model.thermal)
    ds['steady'] = st['decay_steady'] = _decay_steady(st)
    return ds


def _decay_record(model, ds) -> dict | None:
    if model.decay_heat is None:
        return None
    if ds is None:
        return _dh.zero_record(model.decay_heat)
    return _dh.kernel_record(ds, ds.get('steady'))


def _solve_text(ds) -> str:
    """record['solve'] of route 'augmented': unchanged without decay heat."""
    if ds is None:
        return ('one splu of the augmented block per omega; every mode solved and refined '
                'once (fixed-precision iterative refinement, same factors)')
    return ('one splu of the augmented block per omega; every mode solved and refined '
            f'{_dh.REFINE_STEPS} times ({_dh.RESIDUAL})')


def _backward_errors(Z, z: np.ndarray, r: np.ndarray, n_state: int) -> tuple[float, float]:
    """Componentwise (Oettli-Prager) backward error over all rows and over
    the thermal rows (index >= n_state)."""
    den = abs(Z)@abs(z)+abs(r)
    res = abs(Z@z-r)
    q = np.divide(res, den, out=np.zeros_like(res), where=den > 0)
    return float(np.max(q)), float(np.max(q[n_state:]))


def _system_power(st: dict, dx_state: np.ndarray, theta: np.ndarray, dm: np.ndarray) -> complex:
    """dP/P0 of the whole core: neutron part, the feedback's direct part and
    the mode's direct part."""
    nT = st['n_nodes']
    nodes = (st['Pmat']@dx_state+st['e'][0]*theta[:nT]+st['e'][1]*theta[nT:]+dm)
    return complex(nodes.sum())


def _environment() -> dict:
    return dict(python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, msrnoise=_MSRNOISE_VERSION,
                machine=platform.machine(),
                threads={k: os.environ.get(k) for k in THREAD_VARS})


def _plant_record(st: dict) -> dict:
    """The derived record of a plant (card P6b): H_T(0), the residence sum
    against loop_time_s and the Wc the primary lumps use."""
    plant = st['plant']
    h0 = plant.response(0.0, st['Wc'])
    return dict(H_T_0=dict(real=h0['H_T'].real, imag=h0['H_T'].imag),
                lumps_at_0={k: dict(real=v.real, imag=v.imag) for k, v in h0.items()
                            if k != 'H_T'},
                Wc_W_per_K=st['Wc'], residence_sum_s=plant.residence_sum_s,
                loop_time_s=st['tau_L'], residence_rtol=PLANT_RESIDENCE_RTOL, q=plant.q,
                loop_entry='-Wc/(w_0 M_f) H_T(omega) at (first salt row, last salt column)')


def _derived(st: dict) -> dict:
    d = _derived_base(st)
    if st['plant'] is not None:         # no key without a plant: records unchanged
        d['loop']['plant'] = _plant_record(st)
    th = st['feedback'].thermal
    if th.separate_heat_transport:      # card P7, D13; no key without the option
        system = st['system']
        d.update(heat_speed_cm_s=float(th.heat_speed_cm_s),
                 heat_loop_time_s=float(th.heat_loop_time_s),
                 precursor_speed_cm_s=float(system.u),
                 precursor_loop_time_s=float(system.loop_time_s))
    if 'window' in st:                  # card R4a2, D2; no key without a window
        d.update(st['window'])
    return d


def _steady_core_rise(st: dict):
    """The steady salt rise over the core, P0/Wc; with decay heat active
    c P0/Wc, c the core-deposited fraction of the steady deposition (card
    P4 D5; REV-81a7d54-03). None for a stagnant system."""
    if not st['flowing']:
        return None
    rise = st['feedback'].thermal.power_W/st['Wc']
    if not st['feedback'].decay_heat_active:
        return rise                     # unchanged without decay heat (bit for bit)
    ds = st.get('decay')                # at_power: the state's own steady deposition
    if ds is not None and ds.get('steady') is not None:
        steady = ds['steady']
    else:                               # feedback: _decay_setup's, or computed here
        steady = st.get('decay_steady') or _decay_steady(st)
    return float(steady['core'])*rise


def _decay_steady(st: dict) -> dict:
    """The steady deposition of the system's own fission-power distribution
    (as _decay_setup)."""
    system, model = st['system'], st['feedback']
    nu = system.group_values('nu_sigma_f')
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    p = (nu[:, None]*system.phi0*dx[None, :]).sum(axis=0)/st['Pi0']
    return _dh.steady(system, model.decay_heat, p, st['partition']['node_of_cell'],
                      st['n_nodes'], model.thermal.salt_power_fraction)


def _cell_derivatives_record(dsa: np.ndarray, dnf: np.ndarray) -> dict:
    """The per-cell channel derivatives (2, G, n) of a CellSystem (card
    TASK-20261201-01 R4a1) as a bounded record: per channel and quantity
    the shape, sha256 (little-endian float64, C order), min and max."""
    out = dict(per_cell=True, note='per-cell (G, n) arrays: shape, sha256, min, max')
    for key, a in (('sigma_a', dsa), ('nu_sigma_f', dnf)):
        out[key] = {name: dict(shape=list(a[c].shape), sha256=noise_sim._sha256_array(a[c]),
                               min=float(a[c].min()), max=float(a[c].max()))
                    for c, name in enumerate(CHANNEL_NAMES)}
    return out


def _masked_cell_derivatives(st: dict) -> tuple[np.ndarray, np.ndarray]:
    """The channel derivatives per cell (2, G, n) of a NoiseSystem with a
    thermal window and attached cells (card TASK-20261201-01 R4a2f): the
    salt channel in every cell, the graphite channel in the window cells
    only."""
    mask = st['attached']['mask']
    n = st['n']
    out = []
    for a in (st['dsa'], st['dnf']):
        out.append(np.array([np.repeat(a[0][:, None], n, axis=1), a[1][:, None]*mask[None, :]]))
    return out[0], out[1]


def _masked_derivatives_record(st: dict) -> dict:
    """channel_derivatives_per_cm_K of a NoiseSystem with attached cells
    (R4a2f): the per-cell record of the masked arrays. A
    density_void.SaltExpansion adds its D and scatter derivatives (card
    TASK-20261211-02 DV1) as keys D and scatter, each a {salt, graphite}
    dict of a G list (D) or a G x G [to][from] list (scatter), not per
    cell: they act on the salt channel, which covers every cell, and their
    graphite entries are zero, so the window mask does not change them; no
    keys for the other channel classes (records unchanged). With D and
    scatter present the record also gains note_D_scatter, which states
    their layout (REV-a7a8265-01); note keeps describing the per-cell
    keys."""
    dsa_c, dnf_c = _masked_cell_derivatives(st)
    expansion = _expansion_derivatives_record(st)
    if expansion:
        expansion['note_D_scatter'] = (
            'D, scatter: not per cell; {salt, graphite} lists of G (D, cm/K) and '
            'G x G [to][from] (scatter, 1/(cm K)); salt acts in every cell, graphite zero')
    return dict(_cell_derivatives_record(dsa_c, dnf_c), graphite_channel=WINDOW_GRAPHITE_CHANNEL,
                **expansion)


def _derived_base(st: dict) -> dict:
    p = st['partition']
    r = st['rates']
    return dict(n_nodes=st['n_nodes'], node_edges_cm=p['edges_cm'].tolist(),
                node_lengths_cm=p['lengths_cm'].tolist(), node_weights=p['weights'].tolist(),
                Pi0=st['Pi0'], node_power_fraction=st['node_power_fraction'].tolist(),
                Wc_W_per_K=st['Wc'],
                steady_core_rise_K=_steady_core_rise(st),
                loop=dict(active=st['loop'], tau_L_s=st['tau_L'], r_T=st['r_T'],
                          note=(None if st['loop'] or not st['flowing'] else
                                'open inlet: T_{-1} = dT_in, loop_return_fraction_T unused')),
                rates_per_s=dict(flow=np.asarray(r['flow']).tolist(),
                                 exchange_salt=r['exchange_salt'],
                                 exchange_graphite=r['exchange_graphite'], sink=r['sink'],
                                 power_salt=np.asarray(r['power_salt']).tolist(),
                                 power_graphite=np.asarray(r['power_graphite']).tolist()),
                direct_power_per_K=dict(salt=st['e'][0].tolist(), graphite=st['e'][1].tolist()),
                channel_derivatives_per_cm_K=(
                    _cell_derivatives_record(st['dsa'], st['dnf']) if _cells(st['system']) else
                    _masked_derivatives_record(st) if 'attached' in st else
                    dict(sigma_a=dict(salt=st['dsa'][0].tolist(), graphite=st['dsa'][1].tolist()),
                         nu_sigma_f=dict(salt=st['dnf'][0].tolist(),
                                         graphite=st['dnf'][1].tolist()),
                         **_expansion_derivatives_record(st))),
                power_definition=POWER_DEFINITION, scaling=SCALING)


def _expansion_derivatives_record(st: dict) -> dict:
    """The D (cm/K) and scatter (1/(cm K), [to][from]) derivatives of a
    density_void.SaltExpansion (card TASK-20261211-02 DV1) or of a
    density_void.VoidChannels (DV3; the expansion channel of the void law's
    temperature part), alone or in a ChannelSet; no keys for the other
    channel classes (records unchanged)."""
    if st.get('dD') is None:
        return {}
    return dict(D=dict(salt=st['dD'][0].tolist(), graphite=st['dD'][1].tolist()),
                scatter=dict(salt=st['dS'][0].tolist(), graphite=st['dS'][1].tolist()))


def thermal_block(system, feedback, omega) -> dict:
    """The thermal rows alone at omega (D3, rate form): matrix T(omega)
    (csc, 2 n_T x 2 n_T, unknowns theta = (T_0..T_{n_T-1},
    Gamma_0..Gamma_{n_T-1}) in K, the feedback's direct power term
    included); power_input (2 n_T, n_T): the rate per unit node power
    fraction dP_j/P0 (diag gamma P0/(w_j M_f) on the salt rows, (1 - gamma)
    P0/(w_j M_g) on the graphite rows), so a prescribed node power fraction
    p gives T(omega) theta = power_input p (+ inlet_input dT_in);
    inlet_input (2 n_T,): Wc/(w_0 M_f) on the first salt row (zero on a
    stagnant system); node_of_cell; record. Decay heat (card
    TASK-20261111-01 P4) is not in these rows: they are the model without
    it (feedback.augmented_block carries it).

    With a thermal window (card TASK-20261201-01 R4a2f) power_input holds
    for the power fraction of the window cells, and power_input_attached
    (2 n_T, n_T) is the rate per unit power fraction of the attached cells:
    P0/(w_j M_f) on the salt rows of the end nodes (node 0 and the last
    node), zero elsewhere, so T(omega) theta = power_input p_window +
    power_input_attached p_attached (+ inlet_input dT_in). No such key
    without a window."""
    w = _check_omega(omega)
    st = _setup(system, feedback)
    nT = st['n_nodes']
    pin = np.zeros((2*nT, nT))
    pin[np.arange(nT), np.arange(nT)] = st['rates']['power_salt']
    pin[nT+np.arange(nT), np.arange(nT)] = st['rates']['power_graphite']
    inlet = np.zeros(2*nT)
    if st['flowing']:
        inlet[0] = st['rates']['flow'][0]
    extra = {}
    if feedback.thermal.window_cm is not None:
        th = feedback.thermal
        rate = th.power_W/(st['partition']['weights']*th.salt_heat_capacity_J_per_K)
        pin_a = np.zeros((2*nT, nT))
        for j in {0, nT-1}:
            pin_a[j, j] = rate[j]
        extra['power_input_attached'] = pin_a
    return dict(matrix=_thermal_matrix(st, w), power_input=pin, inlet_input=inlet, **extra,
                node_of_cell=st['partition']['node_of_cell'].copy(), omega_rad_s=w,
                record=dict(kind='msrnoise.feedback.thermal_block', omega_rad_s=w,
                            inputs=feedback.describe(), derived=_derived(st),
                            layout='theta = (T_0..T_{n_T-1}, Gamma_0..Gamma_{n_T-1}) in K',
                            environment=_environment()))


def augmented_block(system, feedback, omega, modes=None) -> dict:
    """The closed-loop block of D6 at omega: matrix (csc, (N + 2 n_T)
    square; unknowns z = (dx, theta), dx the noise_sim state (phi_1..phi_G,
    C_1..C_C per cell), theta = (T, Gamma) in K), with its parts A (the
    open-loop block), B_T, coupling (the -P rows, 2 n_T x N), T (thermal
    rows) and power_map (n_T x N: dP_j/P0 per unit dx); with modes (a
    sequence of noise_sim.Mode / InletTemperatureMode /
    density_void.PressureMode) also rhs (M, N + 2 n_T), the right sides
    (b_m, b_T,m). record: inputs, scaling,
    environment. A density_void.AttributedMode gives its wrapped mode's
    right side; the accounting rules apply and record['accounting'] is
    added as in kernel (card TASK-20261211-02 DV2)."""
    w = _check_omega(omega)
    st = _setup(system, feedback)
    if feedback.decay_heat_active:
        return _augmented_block_decay(st, w, modes)
    Z, A, T = _augmented(st, w)
    out = dict(matrix=Z, A=A, B_T=st['B_T'].copy(), coupling=st['coupling'].copy(), T=T,
               power_map=st['Pmat'].copy(), n_state=st['N'], n_nodes=st['n_nodes'],
               omega_rad_s=w,
               layout=('z = (phi_1..phi_G, C_1..C_C per cell, T_0..T_{n_T-1}, '
                       'Gamma_0..Gamma_{n_T-1})'),
               record=dict(kind='msrnoise.feedback.augmented_block', omega_rad_s=w,
                           inputs=feedback.describe(), derived=_derived(st),
                           open_loop_block=_open_block_name(system),
                           environment=_environment()))
    if feedback.decay_heat is not None:
        out['record']['decay_heat'] = _dh.zero_record(feedback.decay_heat)
    acc = _channels_accounting(feedback.channels) if modes is None else None
    if modes is not None:
        modes, acc = _resolve_modes(modes, system, feedback.channels)
        rhs = []
        for m in modes:
            b, bT = _rhs(st, m, w)
            rhs.append(np.concatenate([b, bT]))
        out['rhs'] = np.array(rhs)
        out['mode_names'] = [m.name for m in modes]
    if acc is not None:                 # card TASK-20261211-02 DV2, D7
        out['record']['accounting'] = acc
    return out


def _augmented_block_decay(st: dict, w: float, modes) -> dict:
    """augmented_block with decay heat (card TASK-20261111-01 P4): z =
    (dx, theta, e_1..e_K), the thermal rows on the deposited power."""
    system, feedback = st['system'], st['feedback']
    ds = _decay_setup(st)
    om = _dh.Omega(ds, w, _open_block(system, w), st['B_T'], _bare_thermal(st, w))
    out = dict(matrix=om.Z, A=om.A, B_T=st['B_T'].copy(), coupling=om.coupling.copy(), T=om.T,
               power_map=st['Pmat'].copy(), deposition_map=om.Dep0.copy(),
               emitter_coupling=[d.copy() for d in om.Dep_e],
               emitter_rows=[blk.op.copy() for blk in om.blocks],
               n_state=st['N'], n_nodes=st['n_nodes'], n_emitter=ds['n_emitter'],
               omega_rad_s=w,
               layout=('z = (phi_1..phi_G, C_1..C_C per cell, T_0..T_{n_T-1}, '
                       'Gamma_0..Gamma_{n_T-1}, e_1..e_K per cell)'),
               record=dict(kind='msrnoise.feedback.augmented_block', omega_rad_s=w,
                           inputs=feedback.describe(), derived=_derived(st),
                           open_loop_block=_open_block_name(system),
                           decay_heat=_decay_record(feedback, ds),
                           environment=_environment()))
    acc = _channels_accounting(feedback.channels) if modes is None else None
    if modes is not None:
        modes, acc = _resolve_modes(modes, system, feedback.channels)
        out['rhs'] = np.array([om.rhs(*_rhs_parts(st, m, w)) for m in modes])
        out['mode_names'] = [m.name for m in modes]
    if acc is not None:                 # card TASK-20261211-02 DV2, D7
        out['record']['accounting'] = acc
    return out


# ---------------------------------------------------------------------------
# flags
# ---------------------------------------------------------------------------

def thermal_omega_res(system, feedback, eps: float = THERMAL_EPS) -> dict | None:
    """D7: omega_T = sqrt(2 eps u^2/(dx_max L)), dx_max the largest node
    length, for a flowing system with two or more nodes; None otherwise
    (the lumped node, a stagnant system). With a separate heat transport
    (card P7, D13) u is the thermal model's heat_speed_cm_s (and its
    refusals apply)."""
    e = _real(eps, 'eps')
    if e <= 0:
        raise ValueError('eps must be finite and positive')
    _check_system(system)
    _check_feedback(feedback)
    heat = _check_heat_transport(system, feedback)
    if system.kind != 'flowing':
        return None
    part = _thermal_partition(system.mesh, feedback.thermal)
    if part['n_nodes'] == 1:
        return None
    dxm = float(part['lengths_cm'].max())
    # card R4a2, D2: the window's length b - a (L without a window)
    L = (float(system.mesh.length) if feedback.thermal.window_cm is None
         else float(part['window_length_cm']))
    u = float(feedback.thermal.heat_speed_cm_s) if heat else float(system.u)
    return dict(omega_T_rad_s=float(np.sqrt(2.0*e*u**2/(dxm*L))), eps=e, u_cm_s=u,
                dx_max_cm=dxm, length_cm=L, formula='omega_T = sqrt(2 eps u^2/(dx_max L))',
                basis=('single-pass first-order upwind damping exp(-omega^2 dx L/(2 u^2)) of '
                       'the salt temperature reaching eps; dx_max the largest node length'),
                limit=('a single-pass estimate: recirculation (r_T > 0) can exceed it near '
                       'loop resonances'))


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------

def _check_modes(modes, system, *, allow_pressure: bool = True) -> tuple:
    modes = tuple(modes)
    kinds = ((noise_sim.Mode, InletTemperatureMode, _dv.PressureMode) if allow_pressure else
             (noise_sim.Mode, InletTemperatureMode))
    if not modes or not all(isinstance(m, kinds) for m in modes):
        raise ValueError('modes must be a nonempty sequence of noise_sim.Mode or '
                         'InletTemperatureMode' + (' (or density_void.PressureMode)'
                                                   if allow_pressure else ''))
    if len({m.name for m in modes}) != len(modes):
        raise ValueError('mode names must be unique')
    if system.kind != 'flowing' and any(isinstance(m, InletTemperatureMode) for m in modes):
        raise ValueError('an inlet-temperature mode needs a flowing system (a stagnant system '
                         'has no inlet)')
    if any(isinstance(m, _dv.PressureMode) for m in modes):
        # card TASK-20261211-02 DV3: the pressure mode acts on a uniform medium
        noise_sim.refuse_cell_system(system, 'density_void.PressureMode (card '
                                             'TASK-20261211-02 DV3)')
    return modes


def _resolve_modes(modes, system, channels, *, allow_pressure: bool = True,
                   pressure_refusal: str | None = None) -> tuple:
    """(modes, accounting) of one call (card TASK-20261211-02 DV2): every
    density_void.AttributedMode replaced by its wrapped mode (it solves as
    that mode), _check_modes on the result, and the rules of
    density_void.accounting applied to the channels and the modes as
    given (refusals are ValueError); accounting is that record when
    density_void.needs_record holds, else None (records unchanged). DV3:
    a density_void.PressureMode is accepted unless allow_pressure is False
    (then ValueError with pressure_refusal, the caller's reason)."""
    raw = tuple(modes)
    if not allow_pressure and any(isinstance(m, _dv.PressureMode) for m in raw):
        raise ValueError(pressure_refusal or 'a density_void.PressureMode is refused here')
    kinds = (noise_sim.Mode, InletTemperatureMode, _dv.AttributedMode, _dv.PressureMode)
    if not raw or not all(isinstance(m, kinds) for m in raw):
        raise ValueError('modes must be a nonempty sequence of noise_sim.Mode or '
                         'InletTemperatureMode (or density_void.AttributedMode, '
                         'density_void.PressureMode)')
    out = _check_modes(tuple(_dv.unwrap(m) for m in raw), system,
                       allow_pressure=allow_pressure)
    acc = _dv.accounting(channels, raw)
    return out, (acc if _dv.needs_record(channels, raw) else None)


def _channels_accounting(channels):
    """The accounting record of a call without modes (rule A only), or
    None when no record is due (card TASK-20261211-02 DV2, D7)."""
    return _dv.accounting(channels) if _dv.needs_record(channels) else None


def _open_loop(system, noise_modes, detectors, omega) -> dict:
    """noise_sim.kernel on the noise_sim modes (its arrays unchanged); with
    no noise_sim mode, the same keys with M = 0."""
    if noise_modes:
        return noise_sim.kernel(system, noise_modes, detectors, omega)
    detectors = tuple(detectors)
    if not detectors or not all(isinstance(d, noise_sim.Detector) for d in detectors):
        raise ValueError('detectors must be a nonempty sequence of Detector')
    if len({d.name for d in detectors}) != len(detectors):
        raise ValueError('detector names must be unique')
    y0 = np.array([d.steady(system) for d in detectors])
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is '
                             "not positive ('own' normalization)")
        d.group_weights(system.G)
    f_hz, omega = spectra.frequency_axes(omega)
    res = noise_sim.advected_omega_res(system)
    if res is not None:
        res = dict(res, modes=[])
    return dict(omega_rad_s=omega, f_hz=f_hz, K=np.empty((omega.size, len(detectors), 0),
                                                         dtype=complex),
                y0=y0, backward_error=np.empty((omega.size, 0)),
                verified_band_rad_s=system.verified_band_rad_s,
                **spectra.band_flags(omega, system.verified_band_rad_s),
                advected_above_omega_res=np.zeros((omega.size, 0), dtype=bool),
                advected_omega_res=res,
                orientation='K[f, detector, mode], evaluated at omega_rad_s = 2 pi f_hz',
                units=[[] for _ in detectors], modes=[],
                detectors=[d.describe(system) for d in detectors],
                system=system.describe(), conventions=spectra.conventions())


def _place(cols_noise, cols_inlet, a_noise, inlet_value, M: int, axis: int,
           cols_press=None, a_press=None):
    """Interleave noise-mode and inlet-mode columns (and, card
    TASK-20261211-02 DV3, the pressure-mode columns a_press at cols_press)
    back into mode order."""
    shape = list(a_noise.shape)
    shape[axis] = M
    out = np.empty(shape, dtype=a_noise.dtype)
    idx = [slice(None)]*len(shape)
    idx[axis] = cols_noise
    out[tuple(idx)] = a_noise
    idx[axis] = cols_inlet
    out[tuple(idx)] = inlet_value
    if cols_press is not None:
        idx[axis] = cols_press
        out[tuple(idx)] = a_press
    return out


def _pressure_open(system, pmodes, detectors, omega: np.ndarray, y0: np.ndarray) -> dict:
    """The open-loop responses of density_void.PressureMode columns (card
    TASK-20261211-02 DV3, D5), solved on the open-loop block as
    noise_sim.kernel solves a noise mode (noise_sim's own solve: one splu
    per omega, componentwise backward error against the open-loop block):
    K (F, D, P), backward_error (F, P), delta_phi (F, P, G, n), delta_c
    (F, P, C, n). The forcing is quasi-static (omega-independent)."""
    forcings = [m.forcing(system, None) for m in pmodes]
    solve = noise_sim._solve_stagnant if system.kind == 'stagnant' else noise_sim._solve_flowing
    F, P, D = omega.size, len(pmodes), len(detectors)
    K = np.empty((F, D, P), dtype=complex)
    be = np.empty((F, P))
    dphi = np.empty((F, P, system.G, system.n), dtype=complex)
    dc = np.empty((F, P, system.C, system.n), dtype=complex)
    for k, w in enumerate(omega):
        phis, cs, b = solve(system, forcings, float(w))
        delta_phi = np.array(phis)
        if not np.all(np.isfinite(delta_phi)) or not np.all(np.isfinite(b)):
            raise FloatingPointError(f'non-finite pressure-mode solve at omega = {w}')
        dphi[k] = delta_phi
        dc[k] = np.array(cs).reshape(P, system.C, system.n)
        be[k] = b
        for j, d in enumerate(detectors):
            K[k, j] = d.apply(system, delta_phi, w, y0[j])
    return dict(K=K, backward_error=be, delta_phi=dphi, delta_c=dc)


def kernel(system, feedback, modes, detectors, omega_rad_s, *, route: str = 'augmented',
           return_states: bool = False, _force_augmented: bool = False) -> dict:
    """Closed-loop K[omega, detector, mode] per unit mode amplitude (D6).

    modes: noise_sim.Mode and InletTemperatureMode (flowing only), unique
    names; a density_void.PressureMode (card TASK-20261211-02 DV3) is a
    driver whose open-loop column (K_open, and K in the zero
    short-circuit, with its backward error) is solved on the open-loop
    block as noise_sim solves a mode; a density_void.AttributedMode solves
    as its wrapped mode (card
    TASK-20261211-02 DV2: density_void.accounting's rules A, B, C, D, F
    apply on every call, refusals are ValueError, and record['accounting']
    is added when the model holds a ChannelSet, SaltExpansion or
    VoidChannels, or a mode is attributed or a PressureMode; otherwise no
    key); detectors: noise_sim.Detector.
    route: 'augmented' (A, of record: one splu of the sparse augmented
    block per omega, every mode solved with it and refined by one step of
    fixed-precision iterative refinement on the same factors) or 'loop'
    (B: the loop algebra on one splu of the open-loop block, X_T = A^-1
    B_T and a dense S).
    With every reactivity coefficient exactly 0.0 (feedback.is_zero) the
    neutron kernel is noise_sim.kernel's, returned unchanged (bitwise; the
    inlet mode gives K = 0), and the temperatures solve T(omega) theta =
    b_T,m + P X_m; _force_augmented=True (a test hook) runs the chosen
    route anyway.

    Returns the noise_sim.kernel keys (K the closed-loop kernel; y0, the
    band flags and advected flags as noise_sim; backward_error (F, M): the
    componentwise backward error against the augmented block, or in the
    zero short-circuit noise_sim's against the open-loop block, 0.0 for an
    inlet mode), plus K_open (F, D, M) (noise_sim.kernel's K, 0 for an
    inlet mode), dT_salt and dT_graphite (F, M, n_T) (K), dT_outlet (F, M)
    (the last node's salt temperature, K), power (F, M) (dP/P0 of the whole
    core), thermal_backward_error (F, M) (the same measure over the thermal
    rows), thermal_above_omega_res ((F,) bool, or None: D7) with
    thermal_omega_res, feedback (the description), response, and record
    (inputs, D3 scaling, route, flags, environment). return_states=True
    adds states (F, M, N + 2 n_T): each mode's z = (dx, theta) as the route
    solved it (in the zero short-circuit: noise_sim's delta_phi and
    delta_c, and the thermal solve).

    Decay heat (feedback.decay_heat set and some power_fraction not 0.0;
    card TASK-20261111-01 P4, D5): the thermal rows take the deposited
    power (msrnoise.decay_heat); the augmented block gains one set of n
    outlet-edge unknowns per salt-carried family (states then (F, M, N +
    2 n_T + K n)) and route 'augmented' refines every mode on the same
    factors with a double-double residual (decay_heat.refined_solve,
    REFINE_STEPS steps; card P4-fix1); route 'loop' eliminates them by
    each family's cyclic recursion; in the zero short-circuit the thermal
    and family rows are solved together and refined the same way;
    thermal_backward_error covers the thermal and family rows;
    deposited_power (F, M) is added (dP_dep/P0 deposited in the core;
    power stays the fission power) and record['decay_heat'] holds the
    families and the steady deposition (core c, loop l, discharged d) of
    the system's own fission-power distribution."""
    if route not in ROUTES:
        raise ValueError(f'route must be one of {ROUTES}, got {route!r}')
    st = _setup(system, feedback)
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    modes, acc = _resolve_modes(modes, system, feedback.channels)
    M = len(modes)
    is_inlet = np.array([isinstance(m, InletTemperatureMode) for m in modes])
    # card TASK-20261211-02 DV3: pressure-mode columns, solved apart from noise_sim
    is_press = np.array([isinstance(m, _dv.PressureMode) for m in modes])
    cols_noise = np.flatnonzero(~is_inlet & ~is_press)
    cols_inlet = np.flatnonzero(is_inlet)
    cols_press = np.flatnonzero(is_press) if is_press.any() else None
    noise_modes = [modes[i] for i in cols_noise]
    # A3: tuple before the open loop, which may consume a generator
    detectors = tuple(detectors)
    ko = _open_loop(system, noise_modes, detectors, omega)
    D = len(detectors)
    F = omega.size
    nT, N, G, n = st['n_nodes'], st['N'], st['G'], st['n']
    y0 = ko['y0']
    po = (None if cols_press is None else
          _pressure_open(system, [modes[i] for i in cols_press], detectors, omega, y0))
    placed = is_inlet.any() or is_press.any()
    K_open = (ko['K'] if not placed else
              _place(cols_noise, cols_inlet, ko['K'], 0.0, M, 2, cols_press,
                     None if po is None else po['K']))
    zero = feedback.is_zero and not _force_augmented
    ds = _decay_setup(st) if feedback.decay_heat_active else None
    nE = 0 if ds is None else ds['n_emitter']
    dT_s = np.empty((F, M, nT), dtype=complex)
    dT_g = np.empty((F, M, nT), dtype=complex)
    power = np.empty((F, M), dtype=complex)
    deposited = None if ds is None else np.empty((F, M), dtype=complex)
    be_th = np.empty((F, M))
    states = np.empty((F, M, N+2*nT+nE), dtype=complex) if return_states else None
    if zero:
        K = K_open.copy()                      # bitwise K_open, not the same array
        be = (ko['backward_error'] if not placed else
              _place(cols_noise, cols_inlet, ko['backward_error'], 0.0, M, 1, cols_press,
                     None if po is None else po['backward_error']))
        for k, w in enumerate(omega):
            if ds is None:
                T = _thermal_matrix(st, w)
            else:                              # decay heat: thermal and emitter rows
                om = _dh.Omega(ds, w, None, None, _bare_thermal(st, w))
                T = om.thermal_subsystem()
                res_T = _dh.DDResidual(T)
            lu_T = splu(T)
            mr = (noise_sim.mode_responses(system, noise_modes, w)
                  if noise_modes else None)
            for jm, m in enumerate(modes):
                if ds is None:
                    _, bT = _rhs(st, m, w)
                else:
                    _, bT, dm_c = _rhs_parts(st, m, w)
                x = np.zeros(N, dtype=complex)
                if is_press[jm]:               # DV3: the open-block pressure response
                    i_p = int(np.flatnonzero(cols_press == jm)[0])
                    x[:G*n] = po['delta_phi'][k, i_p].ravel()
                    x[G*n:] = po['delta_c'][k, i_p].ravel()
                elif not is_inlet[jm]:
                    i_n = int(np.flatnonzero(cols_noise == jm)[0])
                    x[:G*n] = mr['delta_phi'][i_n].ravel()
                    x[G*n:] = mr['delta_c'][i_n].ravel()
                rhs = bT-st['coupling']@x if ds is None else om.thermal_rhs(x, bT, dm_c)
                if ds is None:
                    y = lu_T.solve(rhs)
                else:                          # decay heat: double-double refinement (P4-fix1)
                    y = _dh.refined_solve(lu_T, T, rhs, res_T)
                if not np.all(np.isfinite(y)):
                    raise FloatingPointError(f'non-finite thermal solve at omega = {w}')
                _, be_th[k, jm] = _backward_errors(T, y, rhs, 0)
                th = y[:2*nT]
                dT_s[k, jm], dT_g[k, jm] = th[:nT], th[nT:]
                power[k, jm] = _system_power(st, x, th, _direct_power(st, m, w))
                if ds is not None:
                    deposited[k, jm] = om.deposited(np.concatenate([x, y]), dm_c)
                if states is not None:
                    states[k, jm] = np.concatenate([x, y])
        used = ('zero short-circuit (noise_sim.kernel; thermal rows alone)' if ds is None else
                'zero short-circuit (noise_sim.kernel; the thermal and decay-heat family rows '
                'solved together and refined on the same factors, double-double residual)')
    else:
        K = np.empty((F, D, M), dtype=complex)
        be = np.empty((F, M))
        for k, w in enumerate(omega):
            if ds is not None:
                om = _dh.Omega(ds, w, _open_block(system, w), st['B_T'], _bare_thermal(st, w))
                Z = om.Z
                parts = [_rhs_parts(st, m, w) for m in modes]
                rfull = [om.rhs(*pt) for pt in parts]
                if route == 'augmented':
                    zs = om.solve_augmented(rfull)
                else:
                    zs = om.solve_loop(splu(om.A), parts)
            else:
                Z, A, T = _augmented(st, w)
                rhs = [_rhs(st, m, w) for m in modes]
                rfull = [np.concatenate(x) for x in rhs]
                if route == 'augmented':
                    lu = splu(Z)
                    zs = []
                    for b, bT in rhs:
                        r = np.concatenate([b, bT])
                        z = lu.solve(r)
                        zs.append(z+lu.solve(r-Z@z))       # one refinement step, same factors
                else:
                    lu = splu(A)
                    Pth = -st['coupling']
                    X_T = lu.solve(st['B_T'].toarray())
                    S = T.toarray()+Pth@X_T
                    zs = []
                    for b, bT in rhs:
                        X_m = lu.solve(b)
                        th = np.linalg.solve(S, bT+Pth@X_m)
                        zs.append(np.concatenate([X_m-X_T@th, th]))
            phis = []
            for jm, (m, z) in enumerate(zip(modes, zs)):
                if not np.all(np.isfinite(z)):
                    raise FloatingPointError(f'non-finite closed-loop solve at omega = {w}')
                be[k, jm], be_th[k, jm] = _backward_errors(Z, z, rfull[jm], N)
                th = z[N:N+2*nT]
                dT_s[k, jm], dT_g[k, jm] = th[:nT], th[nT:]
                power[k, jm] = _system_power(st, z[:N], th, _direct_power(st, m, w))
                if ds is not None:
                    deposited[k, jm] = om.deposited(z, parts[jm][2])
                phis.append(z[:G*n].reshape(G, n))
                if states is not None:
                    states[k, jm] = z
            delta_phi = np.array(phis)
            for j, d in enumerate(detectors):
                K[k, j] = d.apply(system, delta_phi, w, y0[j])
        used = route
    adv = (ko['advected_above_omega_res'] if not placed else
           _place(cols_noise, cols_inlet, ko['advected_above_omega_res'], False, M, 1,
                  cols_press, False))
    tres = thermal_omega_res(system, feedback)
    t_above = None if tres is None else omega > tres['omega_T_rad_s']
    units = []
    for jd, d in enumerate(detectors):
        row, it = [], iter(ko['units'][jd])
        for m in modes:
            row.append(f'({d.unit()}) per unit mode amplitude (K of inlet salt temperature)'
                       if isinstance(m, InletTemperatureMode) else
                       f'({d.unit()}) per unit mode amplitude ({_dv.PRESSURE_UNIT_TEXT})'
                       if isinstance(m, _dv.PressureMode) else next(it))
        units.append(row)
    mode_desc, it = [], iter(ko['modes'])
    for m in modes:
        mode_desc.append(m.describe() if isinstance(m, (InletTemperatureMode, _dv.PressureMode))
                         else next(it))
    out = dict(ko)
    out.update(K=K, backward_error=be, advected_above_omega_res=adv, units=units,
               modes=mode_desc, K_open=K_open, dT_salt=dT_s, dT_graphite=dT_g,
               dT_outlet=dT_s[:, :, -1].copy(), power=power, thermal_backward_error=be_th,
               thermal_above_omega_res=t_above, thermal_omega_res=tres,
               feedback=feedback.describe(),
               **({} if states is None else dict(states=states)),
               **({} if deposited is None else dict(deposited_power=deposited)),
               response=('first-order linear response about the critical steady state '
                         'with temperature reactivity feedback (closed loop, D6)'),
               record=dict(kind='msrnoise.feedback.kernel', route=route, used=used,
                           solve=(None if zero else
                                  _solve_text(ds) if route == 'augmented' else
                                  'one splu of the open-loop block per omega; X_m, X_T = '
                                  'A^-1 B_T, dense S = T + P X_T, theta = S^-1 (b_T + P X_m), '
                                  'dx = X_m - X_T theta'),
                           zero_short_circuit=bool(zero),
                           forced_augmented=bool(_force_augmented),
                           inputs=feedback.describe(), derived=_derived(st),
                           backward_error=('against the augmented block (all rows)'
                                           if not zero else
                                           'noise_sim.kernel (open-loop block); 0.0 for an '
                                           'inlet mode'),
                           thermal_backward_error=(
                               ('the thermal rows of the augmented block' if ds is None else
                                'the thermal and decay-heat family rows of the augmented block')
                               if not zero else
                               ('the thermal solve T(omega) theta = b_T,m + P X_m' if ds is None
                                else 'the coupled thermal and decay-heat family solve on (theta, '
                                     'e_1..e_K), refined on the same factors')),
                           open_loop_block=_open_block_name(system),
                           **({} if feedback.decay_heat is None else
                              dict(decay_heat=_decay_record(feedback, ds))),
                           flags=dict(thermal_omega_res=tres,
                                      thermal_above_count=(None if t_above is None
                                                           else int(t_above.sum())),
                                      below_verified_band_count=int(
                                          np.sum(ko['below_verified_band'])),
                                      above_verified_band_count=int(
                                          np.sum(ko['above_verified_band']))),
                           environment=_environment(),
                           **({} if acc is None else dict(accounting=acc))))
    return out


# ---------------------------------------------------------------------------
# reactivity coefficients
# ---------------------------------------------------------------------------

RHO_DEFINITION = ('rho(dT) = 1 - k(0)/k(dT): the reactivity of a uniform temperature change '
                  'relative to the system\'s own FV-critical base (rho = 1 - 1/k with '
                  'nu_sigma_f/k_FV); alpha = (rho(+1 K) - rho(-1 K))/2 = k0 (1/k(-1 K) - '
                  '1/k(+1 K))/2')


def reactivity_coefficients(system, feedback) -> dict:
    """Uniform-temperature reactivity per channel (salt, graphite), 1/K.
    Flowing systems: central differences at +-1 K of k_FV from
    surrogate.lambda_mode (the system's mesh, critical medium, faces and
    loop), rho(dT) = 1 - k(0)/k(dT). Stagnant systems (uniform reflecting,
    k = nu_sigma_f/sigma_a): analytic, d ln k/dT = f/nu_sigma_f -
    a/sigma_a. For production channels the exact value is alpha. A
    density_void.SaltExpansion (card TASK-20261211-02 DV1) moves D and
    scatter with sigma_a and nu_sigma_f in the salt channel's k_FV; on a
    stagnant (uniform reflecting) system it has no leakage. With a
    thermal window and attached cells (card TASK-20261201-01 R4a2f) the
    graphite channel acts in the window cells only, as in the kernel, so
    its value is alpha_graphite times the window's importance-weighted
    production fraction; the salt channel acts in every cell."""
    st = _setup(system, feedback)
    dsa, dnf = st['dsa'], st['dnf']
    if system.kind == 'stagnant':
        nu = float(system.group_values('nu_sigma_f')[0])
        sa = float(system.group_values('sigma_a')[0])
        alpha = [float(dnf[c, 0]/nu-dsa[c, 0]/sa) for c in range(2)]
        table = None
        k0 = nu/sa
        method = 'analytic: k = nu_sigma_f/sigma_a, d rho/dT = d ln k/dT = f/nu_sigma_f - a/sigma_a'
    elif _cells(system):
        # card TASK-20261201-01 R4a1: the per-cell system's own arrays, the channel
        # derivatives per cell (production channels only: DerivativeChannels refuse it)
        from . import surrogate
        G = system.G
        cv = {key: system.cell_values(key) for key in ('D', 'v', 'sigma_a', 'nu_sigma_f',
                                                        'chi_prompt', 'scatter')}

        def k_of(sa_c, nf_c) -> float:
            s = surrogate.lambda_mode(system.mesh, cv['D'], cv['v'], sa_c, nf_c,
                                      system.precursors, u=system.u, scatter=cv['scatter'],
                                      chi_prompt=cv['chi_prompt'], groups=G,
                                      left=system.faces[0], right=system.faces[1],
                                      loop_time_s=system.loop_time_s,
                                      return_fraction=system.return_fraction)
            return float(s.k)

        sa0, nf0 = cv['sigma_a'], cv['nu_sigma_f']
        k0 = k_of(sa0, nf0)
        alpha, table = [], {}
        for c, name in enumerate(CHANNEL_NAMES):
            kp = k_of(sa0+dsa[c], nf0+dnf[c])
            km = k_of(sa0-dsa[c], nf0-dnf[c])
            alpha.append(float(k0*(1.0/km-1.0/kp)/2.0))
            table[name] = dict(k_plus_1K=kp, k_minus_1K=km)
        method = ('central differences at +-1 K of k_FV (surrogate.lambda_mode, the '
                  'dominant eigenvalue of the FV block) on the per-cell system\'s mesh, '
                  'arrays, faces and loop (noise_sim.CellSystem)')
        if 'attached' in st:
            method += ('; the graphite channel in the thermal window\'s cells only (card '
                       'TASK-20261201-01 R4a2f)')
    else:
        from . import surrogate     # lazy: reactivity_coefficients only (card P1 API)
        p = flowing._group_arrays(system.medium)
        G, n = system.G, system.n

        def cells(a):
            return np.repeat(np.asarray(a, dtype=float)[:, None], n, axis=1)

        def k_of(sa_g, nf_g, D_g=p['D'], sc=p['scatter']) -> float:
            s = surrogate.lambda_mode(system.mesh, cells(D_g), cells(p['v']), cells(sa_g),
                                      cells(nf_g), system.precursors, u=p['u'],
                                      scatter=sc, chi_prompt=p['chi_prompt'],
                                      groups=G, left=system.faces[0], right=system.faces[1],
                                      loop_time_s=system.loop_time_s,
                                      return_fraction=system.return_fraction)
            return float(s.k)

        def k_cells(sa_c, nf_c) -> float:
            s = surrogate.lambda_mode(system.mesh, cells(p['D']), cells(p['v']), sa_c, nf_c,
                                      system.precursors, u=p['u'],
                                      scatter=p['scatter'], chi_prompt=p['chi_prompt'],
                                      groups=G, left=system.faces[0], right=system.faces[1],
                                      loop_time_s=system.loop_time_s,
                                      return_fraction=system.return_fraction)
            return float(s.k)

        sa0, nf0 = p['sigma_a'], p['nu_sigma_f']
        k0 = k_of(sa0, nf0)
        alpha, table = [], {}
        att = st.get('attached')
        for c, name in enumerate(CHANNEL_NAMES):
            if att is not None and c == 1:
                # card R4a2f: the graphite channel in the window cells only
                m = att['mask'][None, :]
                kp = k_cells(cells(sa0)+dsa[c][:, None]*m, cells(nf0)+dnf[c][:, None]*m)
                km = k_cells(cells(sa0)-dsa[c][:, None]*m, cells(nf0)-dnf[c][:, None]*m)
            elif st['dD'] is not None and (np.any(st['dD'][c] != 0)
                                           or np.any(st['dS'][c] != 0)):
                # card TASK-20261211-02 DV1: salt expansion also moves D and scatter
                dD_c, dS_c = st['dD'][c], st['dS'][c]
                kp = k_of(sa0+dsa[c], nf0+dnf[c], p['D']+dD_c, p['scatter']+dS_c)
                km = k_of(sa0-dsa[c], nf0-dnf[c], p['D']-dD_c, p['scatter']-dS_c)
            else:
                kp = k_of(sa0+dsa[c], nf0+dnf[c])
                km = k_of(sa0-dsa[c], nf0-dnf[c])
            alpha.append(float(k0*(1.0/km-1.0/kp)/2.0))
            table[name] = dict(k_plus_1K=kp, k_minus_1K=km)
        method = ('central differences at +-1 K of k_FV (surrogate.lambda_mode, the '
                  'dominant eigenvalue of the FV block) on the system mesh, faces and loop')
        # PL2-D6, REV-e01157c-52; PL3-D1 N15: a clause only for a nonzero part (a zero
        # SaltExpansion or VoidChannels moves nothing)
        parts = _dv._parts(feedback.channels)
        if any(isinstance(q, _dv.SaltExpansion) and not q.is_zero for q in parts):
            method += ('; salt expansion moves sigma_a, nu_sigma_f, D and scatter by its '
                       'configured shares (card TASK-20261211-02 DV1)')
        if any(isinstance(q, _dv.VoidChannels) and not q.is_zero for q in parts):
            method += ('; void feedback (density_void.VoidChannels) moves sigma_a, nu_sigma_f, '
                       'D and scatter by the configured shares of its SaltExpansion(c_T/(1 - '
                       'alpha0), shares) (card TASK-20261211-02 DV3)')
        if att is not None:
            method += ('; the graphite channel in the thermal window\'s cells only (card '
                       'TASK-20261201-01 R4a2f)')
    return dict(alpha_salt_per_K=alpha[0], alpha_graphite_per_K=alpha[1], k0=float(k0),
                k_table=table, definition=RHO_DEFINITION, method=method,
                record=dict(kind='msrnoise.feedback.reactivity_coefficients',
                            inputs=feedback.describe(),
                            system=dict(name=system.name, kind=system.kind,
                                        n_cells=system.n, faces=list(system.faces),
                                        loop_time_s=system.loop_time_s,
                                        return_fraction=system.return_fraction),
                            channel_derivatives_per_cm_K=(
                                _cell_derivatives_record(dsa, dnf) if _cells(system) else
                                _masked_derivatives_record(st) if 'attached' in st else
                                dict(sigma_a=dsa.tolist(), nu_sigma_f=dnf.tolist(),
                                     **({} if st['dD'] is None else
                                        dict(D=st['dD'].tolist(), scatter=st['dS'].tolist())))),
                            environment=_environment()))
