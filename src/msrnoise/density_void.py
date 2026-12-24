"""Density and void feedback (card TASK-20261211-02): the salt's thermal
expansion with its leakage and removal terms (DV1), one accounting of
each physical effect (DV2), and void feedback with the pressure mode
(DV3).

Model (card D1-D3; harmonic convention exp(+i omega t)):

* **Leakage derivative (D1).** ``leakage_derivative(mesh, D, delta, left,
  right)`` is the sparse L'(D)[delta], the derivative of
  ``flowing.leakage`` along a per-cell direction delta, written as the
  derivative of the series-resistance conductance at every interior face,
  K = 2 D_i D_j/(dx_i D_j + dx_j D_i) (j = i + 1), whatever form
  ``flowing.leakage`` evaluates at the base D:
  dK = 2 [(delta_i D_j + D_i delta_j)(dx_i D_j + dx_j D_i) - D_i D_j
  (dx_i delta_j + dx_j delta_i)]/(dx_i D_j + dx_j D_i)^2, evaluated in its
  equal, subtraction-free form dK = dK/dD_i delta_i + dK/dD_j delta_j with
  dK/dD_i = 2 dx_i D_j^2/S^2, dK/dD_j = 2 dx_j D_i^2/S^2, S = dx_i D_j +
  dx_j D_i. Entries dK/dx_i (row i) and dK/dx_j (row j), diagonal minus
  both; a zero-flux face diag -= 2 delta_b/dx_b^2; reflecting, vacuum and
  robin faces contribute nothing (the model's vacuum and robin face
  currents do not depend on D). Same sign convention as flowing.leakage.
  At a face of equal widths the K form and flowing.leakage's harmonic mean
  over the centre distance are one function of D; at a face of unequal
  widths and equal D they agree in value but not in their partial
  derivatives, and central differences of flowing.leakage converge to the
  K form (its branch is taken as soon as D differs across the face).
* **Salt expansion (D2).** ``SaltExpansion(beta_V_per_K, shares)``: per
  kelvin of node salt temperature, on the system's critical values,
  dsigma_a,g = -beta_V s_a,g sigma_a,g, dnu_sigma_f,g = -beta_V s_f,g
  nu_sigma_f,g (as feedback.density_channels computes them), dD_g =
  +beta_V s_D,g D_g and dscatter[g, h] = -beta_V s_S,h scatter[g, h] for
  g != h (s_S per source group h; the self-scatter scatter[g, g] does not
  enter the block). No graphite terms (row 1 of every array is zero).
  ``is_zero`` iff beta_V == 0.0, and then every array is +0.0.
* **Forcing (D3).** In feedback._setup the salt column of node j of B_T
  = (dA/dtheta) x0 gains, on the neutron rows of group g, the leakage part
  -L'(D_g)[dD_g 1_{N_j}] phi0_g (the block carries -leakage), evaluated
  face by face as differences phi0_g,i+1 - phi0_g,i (exactly zero on a flat
  flux between reflecting faces), and per pair g != h the removal part
  +dscatter[g, h] phi0_h on row h and -dscatter[g, h] phi0_h on row g
  (minus noise_field.RemovalTerm's forcing, restricted to N_j). Precursor
  rows and the direct power term are unchanged (D and scatter do not
  produce). With dD and dscatter all zero, B_T is assembled by the
  unchanged code path.

One accounting of each effect (card D6, D7; DV2):

* **Registry.** ``EFFECTS``: salt_temperature (children .density, the
  expansion, and .spectral, every other salt-temperature mechanism),
  graphite_temperature, void (children .temperature, .pressure,
  .gas_mass), inlet_temperature. ``overlaps(a, b)``: equal, or one is the
  other followed by '.' and more. A part with every coefficient exactly
  0.0 carries no effect.
* **Parts and modes.** Every channel class has ``effects``;
  ``ChannelSet(parts)`` sums its parts in part order (one part: that
  part's arrays bit for bit) and refuses overlapping effects (rule A);
  ``attributed(mode, effect)`` wraps a noise_sim.Mode as a prescribed
  cause of one registry effect (feedback.kernel and at_power.kernel solve
  it as the wrapped mode). Rule B refuses an attributed mode whose effect
  overlaps a feedback part's or a driver mode's (a mode with role
  'driver', matched by its effect: the inlet-temperature mode, DV3's
  PressureMode; owner ruling 2026-12-14, REV-a35f62c-01); rule C: drivers
  never conflict with feedback parts or with each other; rule D: an
  untagged mode is accepted and listed unattributed; rule F: one void law
  per kernel call.
* **Record.** ``accounting(channels, modes)`` applies the rules and
  returns effect -> role (feedback with the part index, prescribed or
  driver with mode names) and the unattributed names; the kernels add it
  as record['accounting'] only when the model holds a ChannelSet or a
  SaltExpansion or a mode is attributed (``needs_record``).

Void feedback and the pressure mode (card D4, D5; DV3):

* **Void law (D4).** ``VoidLaw(mean_void_fraction, temperature_coefficient_per_K,
  pressure_coefficient)``: d alpha_j = c_T T_j + c_P dP/P0, T_j the node
  salt temperature, the pressure uniform in the core and quasi-static
  (void_noise's M-C1 assumption, owner ruling OQ-11: one scalar per
  frequency); alpha0 in [0, 1); compared by value (rule F).
  ``ideal_gas_void_law(alpha0, gas_temperature_K, beta_V_per_K)``: fixed
  gas moles per node, an ideal gas at the salt temperature, the salt volume
  expanding by beta_V: c_T = alpha0 (1 - alpha0)(1/T_K - beta_V), c_P =
  -alpha0 (1 - alpha0) (OQ-2). The salt cross sections scale with the salt
  volume fraction: dX = -s_X X d alpha/(1 - alpha0) (sigma_a, nu_sigma_f,
  scatter), dD = +s_D D d alpha/(1 - alpha0).
* **Void channel (D5).** ``VoidChannels(law, shares)`` is
  SaltExpansion(c_T/(1 - alpha0), shares) (that double, that code path),
  effect void.temperature, is_zero iff c_T == 0.0.
* **Pressure mode (D5).** ``PressureMode(name, law, shares)``: amplitude
  dP/P0 ('relative pressure'), uniform in every cell; its forcing is
  ``expansion_forcing`` of SaltExpansion(c_P/(1 - alpha0), shares) (the
  negative of that channel's one-node B_T column), its direct power
  enters the thermal rows as a fission mode's; effect void.pressure, role
  driver (rule C; rule B refuses an attributed mode on an overlapping
  effect beside it). feedback.kernel solves its column on the open block
  for K_open and in the zero short-circuit.

Limits (card OQ-1, OQ-8, OQ-6): the salt speed is held (constant
volumetric flow at fixed geometry), no graphite expansion; per-cell
systems (noise_sim.CellSystem) and time_domain refuse SaltExpansion,
VoidChannels and PressureMode (card TASK-20261211-02 DV1, DV3); at_power
accepts them (DV4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from . import flowing, noise_sim, perturbations
from .mesh import Mesh1D

CARD = 'card TASK-20261211-02 DV1'
SHARE_KEYS = ('sigma_a', 'nu_sigma_f', 'D', 'scatter')
SHARE_DEFAULTS = dict(nu_sigma_f=1.0, D=1.0, scatter=1.0)
EXPANSION_DEFINITION = (
    'per K of node salt temperature, on the critical values: dsigma_a,g = -beta_V s_a,g '
    'sigma_a,g, dnu_sigma_f,g = -beta_V s_f,g nu_sigma_f,g, dD_g = +beta_V s_D,g D_g, '
    'dscatter[g, h] = -beta_V s_S,h scatter[g, h] (g != h); no graphite terms')
LEAKAGE_DERIVATIVE = (
    'L\'(D)[delta] of flowing.leakage, the series-resistance conductance K = 2 D_i D_j/'
    '(dx_i D_j + dx_j D_i) differentiated at every interior face; zero-flux face '
    'diag -= 2 delta_b/dx_b^2; reflecting, vacuum and robin faces none')


def _finite_real(value, name: str) -> float:
    """A finite real number (bool, complex and strings refused)."""
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
        raise ValueError(f'{name} must be a finite real number, got {value!r}')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite real number, got {value!r}') from None
    if not np.isfinite(v):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return v


def _share(value, key: str) -> np.ndarray:
    """A share: a scalar or a 1-D list, finite, in [0, 1] (read-only array)."""
    a = np.asarray(value)
    if np.iscomplexobj(a) or a.dtype == bool:
        raise ValueError(f'shares[{key!r}] must be real')
    try:
        a = np.array(a, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f'shares[{key!r}] must be a real scalar or one value per '
                         'group') from None
    if a.ndim > 1 or a.size < 1 or not np.all(np.isfinite(a)):
        raise ValueError(f'shares[{key!r}] must be a finite scalar or a 1-D list (one '
                         'value per group)')
    if np.any(a < 0) or np.any(a > 1):
        raise ValueError(f'shares[{key!r}] must lie in [0, 1]')
    a.setflags(write=False)
    return a


def _per_group(a: np.ndarray, G: int, key: str) -> np.ndarray:
    if a.ndim == 0:
        return np.full(G, float(a))
    if a.shape != (G,):
        raise ValueError(f'shares[{key!r}] has {a.size} values for G = {G} groups (a scalar '
                         'for every group or one value per group)')
    return np.array(a, dtype=float)


def _check_direction(mesh: Mesh1D, D, delta, left: str, right: str):
    if not isinstance(mesh, Mesh1D):
        raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
    n = mesh.n_cells
    D = np.asarray(D, dtype=float)
    if D.shape != (n,) or not np.all(np.isfinite(D)) or np.any(D <= 0):
        raise ValueError('D must be one positive finite value per cell')
    d = np.asarray(delta)
    if np.iscomplexobj(d):
        raise ValueError('delta must be real')
    d = np.asarray(d, dtype=float)
    if d.shape != (n,) or not np.all(np.isfinite(d)):
        raise ValueError('delta must be one finite value per cell')
    for b in (left, right):
        if b not in flowing._BOUNDS:
            raise ValueError(f'boundary must be one of {flowing._BOUNDS}, got {b!r}')
    return D, d


def _face_partials(mesh: Mesh1D, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dK/dD_i and dK/dD_(i+1) at each interior face i (n - 1 each) of the
    series-resistance conductance K = 2 D_i D_j/(dx_i D_j + dx_j D_i)."""
    dx = np.asarray(mesh.cell_widths, dtype=float)
    Di, Dj = D[:-1], D[1:]
    dxi, dxj = dx[:-1], dx[1:]
    S = dxi*Dj+dxj*Di
    S2 = S*S
    return 2.0*dxi*Dj*Dj/S2, 2.0*dxj*Di*Di/S2


def leakage_derivative(mesh: Mesh1D, D, delta, left: str = 'reflecting',
                       right: str = 'reflecting', gamma_left=None,
                       gamma_right=None) -> sp.csc_matrix:
    """L'(D)[delta] (card D1): the derivative of flowing.leakage(mesh, D,
    left, right, gamma_left, gamma_right) along the per-cell direction
    delta, the series-resistance form at every interior face (module
    docstring), same sign convention. D: one positive finite value per
    cell; delta: one finite real value per cell. gamma_left / gamma_right
    are checked as flowing.leakage checks them (a robin face needs one) and
    do not enter: a vacuum or robin face current does not depend on D.
    ValueError on invalid input."""
    D, d = _check_direction(mesh, D, delta, left, right)
    for b, g, name in ((left, gamma_left, 'gamma_left'), (right, gamma_right, 'gamma_right')):
        if b in ('vacuum', 'robin'):
            flowing._face_gamma(b, g, name)
    n = mesh.n_cells
    dx = np.asarray(mesh.cell_widths, dtype=float)
    pa, pb = _face_partials(mesh, D)
    dK = pa*d[:-1]+pb*d[1:]
    upper = dK/dx[:-1]
    lower = dK/dx[1:]
    diag = np.zeros(n)
    diag[:-1] -= upper
    diag[1:] -= lower
    if left == 'zero_flux':
        diag[0] -= 2.0*d[0]/dx[0]/dx[0]
    if right == 'zero_flux':
        diag[-1] -= 2.0*d[-1]/dx[-1]/dx[-1]
    return sp.diags([lower, diag, upper], [-1, 0, 1], shape=(n, n),  # type: ignore[return-value]
                    format='csc')


def leakage_columns(mesh: Mesh1D, D, dD: float, phi: np.ndarray, node: np.ndarray,
                    left: str, right: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The leakage part of B_T for one group (card D3): entries (rows, node
    indices, values) of -L'(D)[dD 1_{N_j}] phi for every node j at once,
    node[i] the node of cell i; face by face, flux differences phi_(i+1) -
    phi_i (exactly zero on a flat phi), each face's two partials sent to the
    columns of the nodes of its two cells. Duplicate (row, node) pairs are
    to be summed (csc assembly)."""
    D = np.asarray(D, dtype=float)
    phi = np.asarray(phi, dtype=float)
    n = mesh.n_cells
    dx = np.asarray(mesh.cell_widths, dtype=float)
    rows, cols, vals = [], [], []
    if n > 1:
        pa, pb = _face_partials(mesh, D)
        diff = phi[1:]-phi[:-1]
        i = np.arange(n-1)
        for part, owner in ((pa, node[:-1]), (pb, node[1:])):
            flux = part*dD*diff              # d(K)(phi_(i+1) - phi_i) of the owner's column
            # L' phi: row i += flux/dx_i, row i+1 -= flux/dx_(i+1); B_T carries minus it
            rows += [i, i+1]
            cols += [owner, owner]
            vals += [-flux/dx[:-1], flux/dx[1:]]
    for b, k in ((left, 0), (right, n-1)):
        if b == 'zero_flux':
            # L' diag -= 2 delta_b/dx_b^2: B_T row k += 2 dD phi_k/dx_k^2
            rows.append(np.array([k]))
            cols.append(np.array([node[k]]))
            vals.append(np.array([2.0*dD*phi[k]/dx[k]/dx[k]]))
    if not rows:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def diffusion_coefficients(system) -> np.ndarray:
    """(G,) D of the system's medium (a stagnant system's scalar D as one
    group)."""
    if system.kind == 'stagnant':
        return np.array([float(system.medium['D'])])
    return flowing._group_arrays(system.medium)['D'].copy()


def scatter_matrix(system) -> np.ndarray:
    """(G, G) scatter[to, from] of the system's medium (zeros without one;
    a stagnant system has one group and none)."""
    if system.kind == 'stagnant':
        return np.zeros((1, 1))
    return flowing._group_arrays(system.medium)['scatter'].copy()


@dataclass(frozen=True, eq=False)
class SaltExpansion:
    """Salt thermal expansion with leakage and removal (card D2): a salt
    temperature rise lowers the salt density, so every salt macroscopic
    cross section falls and the diffusion coefficient rises, per kelvin of
    node salt temperature, on the system's critical values:
    dsigma_a,g = -beta_V s_a,g sigma_a,g, dnu_sigma_f,g = -beta_V s_f,g
    nu_sigma_f,g, dD_g = +beta_V s_D,g D_g, dscatter[g, h] = -beta_V s_S,h
    scatter[g, h] (g != h). beta_V_per_K: the volumetric expansion
    coefficient (1/K), finite. shares: a dict with 'sigma_a' (required),
    'nu_sigma_f', 'D', 'scatter' (default 1.0 each), each a scalar or one
    value per group in [0, 1] ('scatter' per source group h). No graphite
    terms. ValueError on invalid input; a share of the wrong length when
    used on a system; a per-cell system (noise_sim.CellSystem)."""
    beta_V_per_K: float
    shares: object

    form = 'expansion'
    records_accounting = True       # card D7 (DV2): a kernel record gains 'accounting'

    def __post_init__(self):
        object.__setattr__(self, 'beta_V_per_K', _finite_real(self.beta_V_per_K,
                                                                'beta_V_per_K'))
        sh = self.shares
        if not isinstance(sh, dict):
            raise ValueError("shares must be a dict with 'sigma_a' (required) and "
                             "'nu_sigma_f', 'D', 'scatter' (default 1.0 each)")
        unknown = set(sh)-set(SHARE_KEYS)
        if unknown:
            raise ValueError(f'unknown share keys {sorted(map(str, unknown))}: use '
                             f'{", ".join(SHARE_KEYS)}')
        if 'sigma_a' not in sh:
            raise ValueError("shares['sigma_a'] is required (the salt share of sigma_a)")
        out = {k: _share(sh[k] if k in sh else SHARE_DEFAULTS[k], k) for k in SHARE_KEYS}
        object.__setattr__(self, 'shares', out)

    @property
    def is_zero(self) -> bool:
        return self.beta_V_per_K == 0.0

    @property
    def effects(self) -> tuple:
        """The effects carried (card D6, DV2): salt_temperature.density, none
        when beta_V == 0.0."""
        return () if self.is_zero else ('salt_temperature.density',)

    def _check(self, system) -> None:
        noise_sim.refuse_cell_system(system, f'density_void.SaltExpansion ({CARD})')
        if not isinstance(system, noise_sim.NoiseSystem):
            raise ValueError('system must be a noise_sim.NoiseSystem')

    def _shares(self, system) -> dict:
        G = system.G
        return {k: _per_group(self.shares[k], G, k) for k in SHARE_KEYS}

    def derivatives(self, system) -> tuple[np.ndarray, np.ndarray]:
        """(dsigma_a, dnu_sigma_f) per unit temperature: arrays (2, G), row 0
        salt, row 1 graphite (zero), 1/(cm K)."""
        self._check(system)
        G = system.G
        s = self._shares(system)
        if self.is_zero:
            return np.zeros((2, G)), np.zeros((2, G))
        bv = self.beta_V_per_K
        dsa = np.array([-bv*s['sigma_a']*system.group_values('sigma_a'), np.zeros(G)])
        dnf = np.array([-bv*s['nu_sigma_f']*system.group_values('nu_sigma_f'), np.zeros(G)])
        return dsa, dnf

    def leakage_derivatives(self, system) -> np.ndarray:
        """dD per unit temperature: (2, G), row 0 salt, row 1 graphite (zero),
        cm/K."""
        self._check(system)
        G = system.G
        s = self._shares(system)
        if self.is_zero:
            return np.zeros((2, G))
        return np.array([self.beta_V_per_K*s['D']*diffusion_coefficients(system),
                         np.zeros(G)])

    def removal_derivatives(self, system) -> np.ndarray:
        """dscatter per unit temperature: (2, G, G), [c, to, from], row 0 salt,
        row 1 graphite (zero); the diagonal (self-scatter) is zero, 1/(cm K)."""
        self._check(system)
        G = system.G
        s = self._shares(system)
        out = np.zeros((2, G, G))
        if self.is_zero:
            return out
        S = scatter_matrix(system)
        bv = self.beta_V_per_K
        for g in range(G):
            for h in range(G):
                if g != h:
                    out[0, g, h] = -bv*s['scatter'][h]*S[g, h]
        return out

    def describe(self) -> dict:
        return dict(form='expansion', beta_V_per_K=self.beta_V_per_K,
                    shares={k: self.shares[k].tolist() for k in SHARE_KEYS},
                    definition=EXPANSION_DEFINITION, leakage=LEAKAGE_DERIVATIVE,
                    card=CARD)


# ---------------------------------------------------------------------------
# DV2: one accounting of each physical effect (card D6, D7)
# ---------------------------------------------------------------------------

CARD_DV2 = 'card TASK-20261211-02 DV2'

#: The effect registry (card D6): name -> meaning. A child name is its
#: parent followed by '.' and one more word.
EFFECTS = {
    'salt_temperature': 'every reactivity effect of the salt temperature (the total)',
    'salt_temperature.density': "the salt's thermal expansion (density)",
    'salt_temperature.spectral': ('every other salt-temperature mechanism: Doppler '
                                  'broadening, spectral shift'),
    'graphite_temperature': 'every reactivity effect of the graphite temperature',
    'void': 'every reactivity effect of the void (gas) fraction',
    'void.temperature': 'the void fraction driven by the salt temperature',
    'void.pressure': 'the void fraction driven by the pressure',
    'void.gas_mass': 'the void fraction driven by the transported gas mass (reserved)',
    'inlet_temperature': 'the inlet salt temperature deviation',
}

ACCOUNTING_RULES = (
    'A: two feedback parts whose effects overlap are refused; B: a prescribed mode '
    'attributed to an effect that overlaps a feedback part\'s or a driver mode\'s is '
    'refused; C: drivers (feedback.InletTemperatureMode, PressureMode) never conflict with '
    'feedback parts or with each other; D: an untagged '
    'noise_sim.Mode is accepted and listed unattributed; F: one void law per kernel call. '
    'Two effects overlap when equal or when one is the other followed by "." and more; '
    'a part with every coefficient exactly 0.0 carries no effect')


def overlaps(a: str, b: str) -> bool:
    """True when the effect names a and b are equal or one is the other
    followed by '.' and more (card D6): a pure string rule, so 'void' and
    'void_x' do not overlap. ValueError unless both are strings."""
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError(f'effect names must be strings, got {a!r} and {b!r}')
    return a == b or a.startswith(b+'.') or b.startswith(a+'.')


def _check_effect(effect) -> str:
    if not isinstance(effect, str) or effect not in EFFECTS:
        raise ValueError(f'unknown effect {effect!r}: the registry names are '
                         f'{", ".join(EFFECTS)} ({CARD_DV2})')
    return effect


def _state_route(effect: str) -> str:
    """The state-variable route of an effect (rule B's message)."""
    salt = ('drive the salt temperature with feedback.InletTemperatureMode (the inlet-'
            'temperature mode) and let the feedback channels carry the effect')
    pressure = ('drive the pressure with density_void.PressureMode and let the void law '
                'carry the effect')
    graphite = ('the graphite temperature is a state of the feedback model (heated by the '
                'salt): drive the salt temperature with feedback.InletTemperatureMode and let '
                "the part's graphite coefficient carry the effect, or set that coefficient to "
                '0.0 to prescribe it')
    gas_mass = ('the transported gas mass (void_noise M-C2) is not a feedback channel or a '
                'driver in this model: prescribe it with one mode attributed to void.gas_mass '
                'and no other mode or part carrying void')
    if effect == 'void':
        return f'{salt}; or {pressure}'
    if overlaps(effect, 'void.pressure'):
        return pressure
    if overlaps(effect, 'void.gas_mass'):
        return gas_mass
    if overlaps(effect, 'graphite_temperature'):
        return graphite
    return salt


def _part_types() -> tuple:
    from . import feedback as _fb       # lazy: feedback imports this module
    return (_fb.ProductionChannels, _fb.DerivativeChannels, SaltExpansion, VoidChannels)


@dataclass(frozen=True, eq=False)
class ChannelSet:
    """Several feedback parts acting together (card D6): parts, a nonempty
    sequence of feedback.ProductionChannels, feedback.DerivativeChannels,
    SaltExpansion and VoidChannels (DV3), summed in part order (dsigma_a, dnu_sigma_f, dD,
    dscatter). Rule A: two parts whose effects overlap are refused
    (ValueError naming the effect and both parts); a part with every
    coefficient exactly 0.0 carries no effect. is_zero iff every part is.
    One part gives that part's arrays bit for bit."""
    parts: object

    form = 'set'
    records_accounting = True

    def __post_init__(self):
        if isinstance(self.parts, (str, bytes)):
            raise ValueError('parts must be a sequence of feedback channel parts')
        try:
            parts = tuple(self.parts)
        except TypeError:
            raise ValueError('parts must be a sequence of feedback channel parts') from None
        if not parts:
            raise ValueError('a ChannelSet needs at least one part')
        types = _part_types()
        for i, p in enumerate(parts):
            if isinstance(p, ChannelSet):
                raise ValueError(f'part {i}: a ChannelSet inside a ChannelSet is refused (pass '
                                 'its parts)')
            if not isinstance(p, types):
                raise ValueError(f'part {i} must be feedback.ProductionChannels, '
                                 'feedback.DerivativeChannels, density_void.SaltExpansion or '
                                 f'density_void.VoidChannels, got {type(p).__name__}')
        object.__setattr__(self, 'parts', parts)
        check_parts(parts)

    @property
    def is_zero(self) -> bool:
        return all(p.is_zero for p in self.parts)

    @property
    def effects(self) -> tuple:
        return tuple(e for p in self.parts for e in p.effects)

    def derivatives(self, system) -> tuple[np.ndarray, np.ndarray]:
        """(dsigma_a, dnu_sigma_f): the parts' arrays summed in part order
        (the first part's arrays, then each further part added)."""
        dsa = dnf = None
        for p in self.parts:
            a, f = p.derivatives(system)
            a = np.asarray(a, dtype=float)
            f = np.asarray(f, dtype=float)
            dsa = a.copy() if dsa is None else dsa+a
            dnf = f.copy() if dnf is None else dnf+f
        return dsa, dnf

    def describe(self) -> dict:
        return dict(form='set', parts=[p.describe() for p in self.parts],
                    effects=list(self.effects),
                    definition='the parts summed in part order (dsigma_a, dnu_sigma_f, dD, '
                               'dscatter); overlapping effects refused (rule A)',
                    card=CARD_DV2)


def _parts(channels) -> tuple:
    return channels.parts if isinstance(channels, ChannelSet) else (channels,)


def check_parts(parts) -> None:
    """Rule A on a sequence of feedback parts: ValueError when two parts
    carry overlapping effects."""
    parts = tuple(parts)
    for i, p in enumerate(parts):
        for j in range(i+1, len(parts)):
            q = parts[j]
            for a in p.effects:
                for b in q.effects:
                    if overlaps(a, b):
                        raise ValueError(
                            f'feedback parts {i} ({p.form}, effect {a!r}) and {j} ({q.form}, '
                            f'effect {b!r}) count the effect {a if len(a) <= len(b) else b!r} '
                            f'twice (rule A, {CARD_DV2}): declare a production salt '
                            "coefficient salt_effect='salt_temperature.spectral' beside salt "
                            'expansion, or drop one part')


def _expansion_like(p) -> bool:
    """A part with D and scatter laws: SaltExpansion or (DV3) VoidChannels."""
    return isinstance(p, (SaltExpansion, VoidChannels))


def expansion_derivatives(channels, system):
    """(dD (2, G), dscatter (2, G, G)) of the expansion parts of channels
    (a SaltExpansion or VoidChannels, or a ChannelSet's SaltExpansion and
    VoidChannels parts summed in part order), or None when no part is
    one."""
    if _expansion_like(channels):
        return channels.leakage_derivatives(system), channels.removal_derivatives(system)
    if not isinstance(channels, ChannelSet):
        return None
    dD = dS = None
    for p in channels.parts:
        if _expansion_like(p):
            a, s = p.leakage_derivatives(system), p.removal_derivatives(system)
            dD = a if dD is None else dD+a
            dS = s if dS is None else dS+s
    return None if dD is None else (dD, dS)


def holds_expansion(channels) -> bool:
    """True when channels is a SaltExpansion or a ChannelSet holding one
    (a VoidChannels is not counted: holds_void)."""
    return any(isinstance(p, SaltExpansion) for p in _parts(channels))


@dataclass(frozen=True, eq=False)
class AttributedMode:
    """A prescribed noise_sim.Mode declared to stand for one physical
    effect (card D6, rule B): it solves as the wrapped mode (feedback.kernel
    and at_power.kernel unwrap it); noise_sim.kernel, noise_field and
    time_domain do not take it (card OQ-12, OQ-6)."""
    mode: object
    effect: str

    role = 'prescribed'
    records_accounting = True

    def __post_init__(self):
        if isinstance(self.mode, AttributedMode):
            raise ValueError('the mode is already attributed (one effect per mode)')
        if not isinstance(self.mode, noise_sim.Mode):
            raise ValueError('an attributed mode wraps a noise_sim.Mode, got '
                             f'{type(self.mode).__name__} (drivers such as '
                             'feedback.InletTemperatureMode carry their own effect)')
        _check_effect(self.effect)

    @property
    def name(self) -> str:
        return self.mode.name

    def describe(self) -> dict:
        return dict(self.mode.describe(), effect=self.effect, role='prescribed')


def attributed(mode, effect: str) -> AttributedMode:
    """The prescribed mode `mode` (a noise_sim.Mode) attributed to the
    registry effect `effect` (an exact name of EFFECTS; ValueError
    otherwise)."""
    return AttributedMode(mode, effect)


def unwrap(mode):
    """The wrapped mode of an AttributedMode; any other mode as given."""
    return mode.mode if isinstance(mode, AttributedMode) else mode


def needs_record(channels, modes=()) -> bool:
    """True when a kernel record gains 'accounting' (card D7): channels is
    a ChannelSet, SaltExpansion or VoidChannels, or a mode is attributed or
    a PressureMode (a driver other than the inlet-temperature mode)."""
    if getattr(channels, 'records_accounting', False):
        return True
    return any(getattr(m, 'records_accounting', False) for m in (modes or ()))


def accounting(channels, modes=()) -> dict:
    """Apply rules A, F, B, C, D (card D6) to the feedback channels and the
    modes of one kernel call and return the record (card D7): effects, a
    dict effect -> {role 'feedback', part, form} | {role 'prescribed',
    modes} | {role 'driver', modes}, unattributed (the untagged
    noise_sim.Mode names), rules, card. ValueError on a refusal (rule A, B
    or F), naming the effect and both parties; rule B covers an attributed
    mode whose effect overlaps a feedback part's or a driver mode's (any
    mode with role 'driver', by its effect key; owner ruling 2026-12-14,
    REV-a35f62c-01), so no effect is both prescribed and driven."""
    parts = _parts(channels)
    check_parts(parts)
    modes = tuple(modes or ())
    # rule F: one void law per kernel call (parts and modes with a law, by value)
    laws = [(f'feedback part {i}', p.law) for i, p in enumerate(parts)
            if getattr(p, 'law', None) is not None]
    laws += [(f'mode {m.name!r}', m.law) for m in modes if getattr(m, 'law', None) is not None]
    for who, law in laws[1:]:
        if law != laws[0][1]:
            raise ValueError(f'{laws[0][0]} and {who} use different void laws (rule F, '
                             f'{CARD_DV2}): one void law per kernel call')
    effects: dict = {}
    for i, p in enumerate(parts):
        for e in p.effects:
            effects[e] = dict(role='feedback', part=i, form=p.form)
    prescribed: dict = {}
    drivers: dict = {}
    unattributed = []
    # the driver modes of the call (role 'driver', by effect key: the inlet-
    # temperature mode, DV3's PressureMode), collected before rule B so that
    # mode order does not matter
    driver_modes = [(m.name, _check_effect(m.effect)) for m in modes
                    if not isinstance(m, AttributedMode)
                    and getattr(m, 'role', None) == 'driver']
    for m in modes:
        if isinstance(m, AttributedMode):
            for i, p in enumerate(parts):
                for e in p.effects:
                    if overlaps(m.effect, e):
                        raise ValueError(
                            f'mode {m.name!r} is attributed to {m.effect!r}, which feedback '
                            f'part {i} ({p.form}, effect {e!r}) already carries (rule B, '
                            f'{CARD_DV2}): the effect would be counted twice; '
                            f'{_state_route(m.effect)}')
            # rule B for drivers (owner ruling 2026-12-14, REV-a35f62c-01)
            for dname, e in driver_modes:
                if overlaps(m.effect, e):
                    raise ValueError(
                        f'mode {m.name!r} is attributed to {m.effect!r}, which the driver mode '
                        f'{dname!r} (effect {e!r}) already drives (rule B, {CARD_DV2}): the '
                        'effect would be counted twice, prescribed and driven; drop the '
                        'attributed mode or the driver')
            prescribed.setdefault(m.effect, []).append(m.name)
        elif getattr(m, 'role', None) == 'driver':     # rule C: drivers never conflict
            drivers.setdefault(_check_effect(m.effect), []).append(m.name)
        elif isinstance(m, noise_sim.Mode):            # rule D
            unattributed.append(m.name)
        else:
            raise ValueError('modes must be noise_sim.Mode, density_void.AttributedMode or a '
                             f'driver mode, got {type(m).__name__}')
    for e, names in prescribed.items():
        effects[e] = dict(role='prescribed', modes=names)
    for e, names in drivers.items():
        effects[e] = dict(role='driver', modes=names)
    return dict(effects=effects, unattributed=unattributed, rules=ACCOUNTING_RULES,
                card=CARD_DV2)


# ---------------------------------------------------------------------------
# DV3: void feedback and the pressure mode (card D4, D5)
# ---------------------------------------------------------------------------

CARD_DV3 = 'card TASK-20261211-02 DV3'
PRESSURE_UNIT = 'relative pressure'
PRESSURE_UNIT_TEXT = ('relative core pressure deviation dP/P0 (uniform in the core, '
                      'quasi-static)')
VOID_DEFINITION = (
    'd alpha_j = c_T T_j + c_P dP/P0 (node salt temperature T_j; pressure uniform in the core and '
    'quasi-static, void_noise M-C1); cross sections scale with the salt volume fraction: dX = '
    '-s_X X d alpha/(1 - alpha0) (sigma_a, nu_sigma_f, scatter), dD = +s_D D d alpha/(1 - alpha0)')
IDEAL_GAS_DEFINITION = (
    'fixed gas moles per node, ideal gas at the salt temperature, salt volume expanding by beta_V: '
    'alpha = V_g/(V_g + V_s), c_T = alpha0 (1 - alpha0)(1/T_K - beta_V), c_P = -alpha0 '
    '(1 - alpha0) (card D4, OQ-2)')


@dataclass(frozen=True)
class VoidLaw:
    """The void law of card D4: d alpha_j = c_T T_j + c_P dP/P0, node salt
    temperature T_j (K) and relative core pressure dP/P0 (uniform in the
    core, quasi-static: void_noise's M-C1 assumption, owner ruling OQ-11).
    mean_void_fraction alpha0 in [0, 1); temperature_coefficient_per_K
    c_T (1/K) and pressure_coefficient c_P (per unit dP/P0), finite.
    Compared by value on these three numbers (rule F); origin (a
    description, not compared) records how the law was built. ValueError
    on invalid input."""
    mean_void_fraction: float
    temperature_coefficient_per_K: float
    pressure_coefficient: float
    origin: object = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        a0 = _finite_real(self.mean_void_fraction, 'mean_void_fraction')
        if not 0.0 <= a0 < 1.0:
            raise ValueError(f'mean_void_fraction alpha0 must lie in [0, 1), got {a0!r}')
        object.__setattr__(self, 'mean_void_fraction', a0)
        object.__setattr__(self, 'temperature_coefficient_per_K', _finite_real(
            self.temperature_coefficient_per_K, 'temperature_coefficient_per_K'))
        object.__setattr__(self, 'pressure_coefficient', _finite_real(
            self.pressure_coefficient, 'pressure_coefficient'))
        if self.origin is not None and not isinstance(self.origin, str):
            raise ValueError('origin must be a string or None')

    @property
    def alpha0(self) -> float:
        return self.mean_void_fraction

    @property
    def c_T(self) -> float:
        return self.temperature_coefficient_per_K

    @property
    def c_P(self) -> float:
        return self.pressure_coefficient

    def describe(self) -> dict:
        d = dict(mean_void_fraction=self.alpha0, temperature_coefficient_per_K=self.c_T,
                 pressure_coefficient=self.c_P, definition=VOID_DEFINITION, card=CARD_DV3)
        if self.origin is not None:
            d['origin'] = self.origin
        return d


def ideal_gas_void_law(alpha0, gas_temperature_K, beta_V_per_K) -> VoidLaw:
    """The ideal-gas void law of card D4 (owner ruling OQ-2): fixed gas
    moles per node, the gas an ideal gas at the salt temperature
    gas_temperature_K (absolute, > 0), the salt volume expanding by
    beta_V_per_K (1/K): c_T = alpha0 (1 - alpha0)(1/T_K - beta_V), c_P =
    -alpha0 (1 - alpha0). alpha0 in [0, 1). ValueError on invalid or
    non-finite input."""
    a0 = _finite_real(alpha0, 'alpha0')
    if not 0.0 <= a0 < 1.0:
        raise ValueError(f'alpha0 must lie in [0, 1), got {a0!r}')
    T = _finite_real(gas_temperature_K, 'gas_temperature_K')
    if not T > 0:
        raise ValueError(f'gas_temperature_K must be positive (absolute), got {T!r}')
    bv = _finite_real(beta_V_per_K, 'beta_V_per_K')
    f = a0*(1.0-a0)
    origin = (f'ideal_gas_void_law(alpha0={a0!r}, gas_temperature_K={T!r}, '
              f'beta_V_per_K={bv!r}): {IDEAL_GAS_DEFINITION}')
    return VoidLaw(a0, f*(1.0/T-bv), -f, origin=origin)


def _check_law(law) -> VoidLaw:
    if not isinstance(law, VoidLaw):
        raise ValueError(f'law must be a density_void.VoidLaw, got {type(law).__name__}')
    return law


@dataclass(frozen=True, eq=False)
class VoidChannels:
    """Void feedback on the temperature rows (card D5): the void law's
    temperature part, d alpha_j = c_T T_j, acting on the salt cross
    sections by dX = -s_X X d alpha/(1 - alpha0) and dD = +s_D D d
    alpha/(1 - alpha0); computed as SaltExpansion(beta_V_per_K = law.c_T/
    (1 - law.alpha0), shares) (that double, that code path: every array is
    that SaltExpansion's bit for bit). law: a VoidLaw; shares as
    SaltExpansion's. Effect void.temperature; is_zero iff c_T == 0.0.
    ValueError on invalid input or a per-cell system."""
    law: object
    shares: object

    form = 'void'
    records_accounting = True

    def __post_init__(self):
        law = _check_law(self.law)
        exp = SaltExpansion(law.c_T/(1.0-law.alpha0), self.shares)
        object.__setattr__(self, 'shares', exp.shares)
        object.__setattr__(self, '_expansion', exp)

    @property
    def expansion(self) -> SaltExpansion:
        """SaltExpansion(c_T/(1 - alpha0), shares): the channel's arrays."""
        return self._expansion     # type: ignore[attr-defined]

    @property
    def beta_equivalent_per_K(self) -> float:
        """c_T/(1 - alpha0), the SaltExpansion coefficient of the channel."""
        return self.expansion.beta_V_per_K

    @property
    def is_zero(self) -> bool:
        return self.law.c_T == 0.0

    @property
    def effects(self) -> tuple:
        """void.temperature; none when c_T == 0.0 (card D6)."""
        return () if self.is_zero else ('void.temperature',)

    def _check(self, system) -> None:
        noise_sim.refuse_cell_system(system, f'density_void.VoidChannels ({CARD_DV3})')

    def derivatives(self, system) -> tuple[np.ndarray, np.ndarray]:
        """(dsigma_a, dnu_sigma_f) (2, G), the SaltExpansion's."""
        self._check(system)
        return self.expansion.derivatives(system)

    def leakage_derivatives(self, system) -> np.ndarray:
        self._check(system)
        return self.expansion.leakage_derivatives(system)

    def removal_derivatives(self, system) -> np.ndarray:
        self._check(system)
        return self.expansion.removal_derivatives(system)

    def describe(self) -> dict:
        return dict(form='void', law=self.law.describe(),
                    shares={k: self.shares[k].tolist() for k in SHARE_KEYS},
                    beta_equivalent_per_K=self.beta_equivalent_per_K,
                    definition=('the void law\'s temperature part on the salt cross sections: '
                                'SaltExpansion(c_T/(1 - alpha0), shares)'),
                    leakage=LEAKAGE_DERIVATIVE, card=CARD_DV3)


def expansion_forcing(channel, system) -> tuple[np.ndarray, np.ndarray | None]:
    """(b_n (G, n), b_C (C, n) or None), complex: the forcing -(dA) x0 of
    the salt-channel change of a SaltExpansion (or VoidChannels) applied
    uniformly in every cell, per unit amplitude (card D3 with one node: the
    negative of the salt column of B_T): the nu_sigma_f part through
    perturbations.fission_forcing (prompt births with chi_prompt on the
    neutron rows, beta_ih on the precursor rows), the sigma_a part through
    perturbations.absorption_source, the leakage part
    +L'(D_g)[dD_g 1] phi0_g and the removal part -dS[g, h] phi0_h on row h
    and +dS[g, h] phi0_h on row g (neutron rows only). b_C is None without
    precursor families or without a nu_sigma_f part."""
    G, n = system.G, system.n
    phi0 = system.phi0
    ones = np.ones(n)
    dsa, dnf = channel.derivatives(system)
    dD = channel.leakage_derivatives(system)[0]
    dS = channel.removal_derivatives(system)[0]
    b_n = np.zeros((G, n), dtype=complex)
    b_c = None
    if np.any(dnf[0] != 0):
        f_n, f_c = perturbations.fission_forcing(phi0, ones, dnf[0], system.precursors,
                                                 group=None, chi_prompt=system.chi_prompt)
        b_n = b_n+f_n
        b_c = f_c if system.C else None
    for g in np.flatnonzero(dsa[0]):
        b_n[g] = b_n[g]+perturbations.absorption_source(phi0, ones, dsa[0, g], int(g))[g]
    if np.any(dD != 0):
        Dg = diffusion_coefficients(system)
        node = np.zeros(n, dtype=int)
        for g in np.flatnonzero(dD):
            r_, _, v_ = leakage_columns(system.mesh, np.full(n, Dg[g]), float(dD[g]), phi0[g],
                                        node, system.faces[0], system.faces[1])
            np.add.at(b_n[g], r_, -v_)
    for g in range(G):
        for h in range(G):
            if g != h and dS[g, h] != 0:
                v_ = dS[g, h]*phi0[h]
                b_n[h] = b_n[h]-v_
                b_n[g] = b_n[g]+v_
    return b_n, b_c


@dataclass(frozen=True, eq=False)
class PressureMode:
    """The prescribed pressure mode of card D5: amplitude dP/P0 (unit
    'relative pressure'), uniform in every cell and quasi-static (owner
    ruling OQ-11); through the void law d alpha = c_P dP/P0 it changes the
    salt cross sections as SaltExpansion(c_P/(1 - alpha0), shares) would
    per kelvin: forcing = expansion_forcing of that change on every cell
    (neutron rows; the nu_sigma_f part through fission_forcing, so the
    precursor rows too), its direct power fraction (1/Pi0) sum dnu_sigma_f
    phi0 dx enters the thermal rows as a fission mode's. A driver of the
    effect void.pressure (rule C; rule B refuses a mode attributed to an
    overlapping effect beside it). Taken by feedback.kernel and
    feedback.augmented_block, and (card TASK-20261211-02 DV4) by
    at_power.kernel and at_power.augmented_block; not by noise_sim.kernel
    or time_domain. ValueError on invalid input or a per-cell
    system."""
    name: str
    law: object
    shares: object

    unit = PRESSURE_UNIT
    advected = False
    effect = 'void.pressure'
    role = 'driver'
    kind = 'pressure'
    records_accounting = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('mode name must be a nonempty string')
        law = _check_law(self.law)
        exp = SaltExpansion(law.c_P/(1.0-law.alpha0), self.shares)
        object.__setattr__(self, 'shares', exp.shares)
        object.__setattr__(self, '_expansion', exp)

    @property
    def expansion(self) -> SaltExpansion:
        """SaltExpansion(c_P/(1 - alpha0), shares): the cross-section change
        per unit dP/P0."""
        return self._expansion     # type: ignore[attr-defined]

    def _check(self, system) -> None:
        noise_sim.refuse_cell_system(system, f'density_void.PressureMode ({CARD_DV3})')
        if not isinstance(system, noise_sim.NoiseSystem):
            raise ValueError('system must be a noise_sim.NoiseSystem')

    def forcing(self, system, omega=None):
        """(b_n (G, n), b_C (C, n) or None) per unit dP/P0 (omega unused:
        quasi-static)."""
        self._check(system)
        return expansion_forcing(self.expansion, system)

    def fission_derivative(self, system) -> np.ndarray:
        """dnu_sigma_f (G,) per unit dP/P0 (1/cm), uniform in every cell."""
        self._check(system)
        return self.expansion.derivatives(system)[1][0]

    def describe(self) -> dict:
        return dict(name=self.name, amplitude_unit=PRESSURE_UNIT,
                    amplitude_unit_text=PRESSURE_UNIT_TEXT, terms=[], advected=False,
                    kind='pressure', effect=self.effect, role=self.role,
                    law=self.law.describe(),
                    shares={k: self.shares[k].tolist() for k in SHARE_KEYS},
                    beta_equivalent=self.expansion.beta_V_per_K,
                    definition=('d alpha = c_P dP/P0 in every cell; the salt cross sections '
                                'change as SaltExpansion(c_P/(1 - alpha0), shares) per unit '
                                'dP/P0 (card D5)'),
                    card=CARD_DV3)


def holds_void(channels) -> bool:
    """True when channels is a VoidChannels or a ChannelSet holding one."""
    return any(isinstance(p, VoidChannels) for p in _parts(channels))
