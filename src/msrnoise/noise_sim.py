"""Frequency-domain noise simulation, P1 library (card TASK-20261003-02):
noise-source modes, ideal in-core detectors and the kernel
K[omega, detector, mode] of the 1-group stagnant and the 1-/2-group flowing
solvers. Spectra (S_y = K S_q K^H + S_e, APSD, coherence, phase, band
variance) are computed by :mod:`msrnoise.spectra` from plain arrays.

Conventions (shared with :mod:`msrnoise.tfm` and :mod:`msrnoise.spectra`):

* harmonic exp(+i omega t); kernels are evaluated at omega = 2 pi f > 0
  rad/s (omega <= 0 is rejected) and oriented ``K[omega, detector, mode]``
  (the ``spectra.propagate_csd`` layout, as TFM-C);
* first-order linear response about the critical steady state, no
  feedback: for mode m, the FV system A(omega) x = b_m(omega) with the
  forcing b_m = -(dA/dp_m) x0 per unit mode amplitude p_m;
* ``K[omega, d, m] = E_d(omega) N_d sum_g w_dg F_d[delta phi_g(omega; m)]``
  with F_d the detector's spatial functional, w_dg its group weights, N_d
  its normalization (``absolute``: 1; ``own``: 1/y0_d, y0_d = the same
  functional of phi0) and E_d its electronics (only when stated).

System (the state about which the response is linearized):

* ``stagnant`` (1 group, u = 0, reflecting, uniform; the operators /
  reference path of run_case): phi0 = ``reference.static_flux``; each omega
  factors the precursor-eliminated operator
  ``operators.noise_operator_reduced`` once (``splu``) and solves every mode
  with it (run_case's solve, bit for bit for its forcing); a precursor-row
  forcing b_C (fission modes) enters through the exact elimination
  b_n + sum_i lambda_i b_C,i/(lambda_i + i omega), and C_i =
  (beta_i nu_sigma_f phi + b_C,i)/(lambda_i + i omega).
* ``flowing`` (1 or more groups, u > 0, uniform medium, the ``flowing`` FV
  block with first-order upwind precursors): the critical sigma_a and phi0
  of ``flowing.static_reference_cell_averages`` (as run_case: the medium's
  sigma_a scaled to criticality by the reference's scan); each omega
  factors ``flowing.coupled_block`` once (``splu``, bit for bit
  ``flowing.solve_coupled``'s ``spsolve``) and solves every mode.

Faces (``NoiseSystem.faces``, (left, right); card TASK-20261012-03 P1):
reflecting by default (both faces; the shipped cases and run_noise). A
flowing system may set ``zero_flux`` on either face (phi_g = 0 on the face,
the FV half-cell current J = 2 D_b phi_b/dx_b), passed to the static
reference and to every FV block; vacuum and robin faces are refused (no
exact steady reference implements them). A stagnant system is reflecting
only.

phi0 carries the unit-production normalization of both references,
integral nu_sigma_f phi0 dx = 1 per unit transverse area (not watts).

Every solve records its componentwise (Oettli-Prager) backward error
max_i |A x - b|_i / (|A| |x| + |b|)_i against the full block (the stagnant
neutron/precursor block ``operators.noise_block``, the flowing
``coupled_block``), as run_case does.

Modes: one scalar process per mode, per unit amplitude. A mode is a sum of
terms; a process that perturbs several quantities coherently (e.g. a density
fluctuation changing absorption and fission together) is ONE mode with the
combined forcing. Term kinds (the forcing generators of
:mod:`msrnoise.perturbations`):

* ``absorption`` delta sigma_a,g: b_n,g = -delta sigma_a,g shape phi0_g
  (``perturbations.absorption_source``);
* ``fission`` delta nu_sigma_f,h: b_n,g = chi_p,g sum_h (1 - beta_h)
  delta_h shape phi0_h, b_C,i = sum_h beta_ih delta_h shape phi0_h
  (``perturbations.fission_forcing``, with the medium's prompt spectrum
  chi_prompt);
* ``source`` an external neutron source delta S_g = shape (n/(cm^3 s)).

Amplitude units (owner decision OD-3): ``relative`` (delta X / X,
dimensionless; the primary convention: delta sigma_a,g = sigma_a,g shape q,
with the critical sigma_a of a flowing system) or absolute ``1/cm``
(delta X = shape q) for cross sections; an external source is absolute
only, ``n/(cm^3 s)`` (phi0 normalization). The terms of one mode share one
unit. Shapes: ``uniform``, ``window`` [x_lo, x_hi] (each cell's overlap
fraction), ``gaussian`` (x0, width; at cell centers), ``advected`` (the
complex amplitude exp(-i omega x/u) at cell centers of a pattern carried by
the salt from the inlet x = 0, ``perturbations.advected_wave_shape``;
flowing systems only) and ``explicit`` (one real or complex value per cell).

Detectors (owner decision OD-5: ideal in-core detectors only, no transport
to an ex-core location, no counting statistics): ``uniform`` (the volume
average of ``detector.project``, called as such), ``window`` [x_lo, x_hi]
(the volume average over the window, sum_i phi_i overlap_i / sum_i
overlap_i) and ``point`` (the cell containing x: left <= x < right; a
point within 1e-12 L of an interior face belongs to the cell on its right,
so a face typed as a decimal lands right on any mesh; x = L the last
cell); group weights w_g; normalization ``absolute`` (per unit
production normalization, not watts) or ``own`` (delta y / y0, y0 the
detector's steady value without electronics); electronics
(``detector.electronics_response``: gain, time_constant_s, delay_s) only
when given, a factor E(omega) on the normalized response (as TFM-C),
recorded in the display name (``+electronics``), unit and description.

Validity: the kernel carries per-omega flags ``below_verified_band`` /
``above_verified_band`` against the system's verified band (the base case's
gated frequency grid: flowing cases [0.1, 1e3] rad/s, where FV vs the
matrix-exponential reference is gated; the stagnant seed [1e-4, 1e3]).
Inside that band an advected mode is verified (card N5) only up to
omega_res = sqrt(2 lambda u eps/dx), eps = 2e-2 (the shipped flowing
rtol), lambda the smallest precursor decay constant, dx the largest cell
width: for a co-moving source the first-order upwind precursor error is
omega^2 dx/(2 lambda u). The kernel flags every (omega, mode) of a mode
with an advected term above omega_res (``advected_above_omega_res``, with
the bound and its inputs in ``advected_omega_res``); with no precursor
family the bound is undefined and every omega of such a mode is flagged.
Values outside the verified range are flagged, not removed.

Per-cell systems (card TASK-20261201-01 R4a1, D1): ``CellSystem`` is a
flowing critical state of a per-cell system (``flowing.coupled_block_arrays``:
per-cell D, v, sigma_a, nu_sigma_f, chi_prompt and scatter, one salt speed,
a loop or an open inlet), built from a ``surrogate.StaticState`` by
``cell_system`` (criticality and positivity checked) or directly. It is not
a ``NoiseSystem`` and has no uniform medium (``medium`` and ``group_values``
raise). ``kernel``, ``mode_responses``, ``Term.forcing`` (a relative unit
scales each cell by its own sigma_a or nu_sigma_f) and
``advected_omega_res`` take it, as do ``feedback.kernel``, ``thermal_block``,
``augmented_block``, ``thermal_omega_res`` and ``reactivity_coefficients``
(production channels, no decay heat); every other consumer refuses it
(``refuse_cell_system``). Every NoiseSystem path is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse.linalg import splu

from . import detector as detector_mod
from . import flowing, operators, perturbations, reference, spectra
from .mesh import Mesh1D, slab_1d

SYSTEM_KINDS = ('stagnant', 'flowing')
SHAPE_KINDS = ('uniform', 'window', 'gaussian', 'advected', 'explicit')
TERM_KINDS = ('absorption', 'fission', 'source')
RELATIVE = 'relative'
CROSS_SECTION_UNIT = '1/cm'
SOURCE_UNIT = 'n/(cm^3 s)'
TERM_UNITS = {'absorption': (RELATIVE, CROSS_SECTION_UNIT),
              'fission': (RELATIVE, CROSS_SECTION_UNIT),
              'source': (SOURCE_UNIT,)}
DETECTOR_KINDS = ('uniform', 'window', 'point')
REFLECTING_FACES = ('reflecting', 'reflecting')
FLOWING_FACES = ('reflecting', 'zero_flux')     # the exact steady reference's faces
NORMALIZATIONS = ('absolute', 'own')
ELECTRONICS_KEYS = ('gain', 'time_constant_s', 'delay_s')
PHI0_NORMALIZATION = ('integral(nu_sigma_f*phi0*dx) = 1 per unit transverse '
                      'area (unit production); not watts')
UNIT_TEXT = {RELATIVE: 'delta X/X (dimensionless)',
             CROSS_SECTION_UNIT: 'delta X in 1/cm',
             SOURCE_UNIT: 'delta S in n/(cm^3 s) (phi0 normalization)'}


def _check_omega(omega) -> float:
    w = float(omega)
    if not np.isfinite(w) or w <= 0:
        raise ValueError(f'omega = {omega!r} rad/s: omega must be finite and > 0 '
                         '(the critical kernel has a 1/omega pole at DC)')
    return w


def _as_list(x) -> list:
    return [float(v) for v in np.atleast_1d(np.asarray(x, dtype=float))]


# ---------------------------------------------------------------------------
# system
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class NoiseSystem:
    """The critical steady state about which the noise response is
    linearized, and the solver path. Build it with stagnant_system,
    flowing_system or system_from_case. phi0: (G, n) real cell averages
    (unit-production normalization); medium: the solver's medium dict (a
    flowing medium carries the critical sigma_a); faces: (left, right),
    'reflecting' (default) or, flowing only, 'zero_flux' per face; steady:
    the steady path of phi0's static reference, 'single_shooting' (default)
    or, flowing only, 'multiple_shooting' (flowing_system's steady)."""
    kind: str
    mesh: Mesh1D
    medium: dict
    precursors: list
    phi0: np.ndarray
    verified_band_rad_s: tuple
    loop_time_s: float | None = None
    return_fraction: float = 1.0
    name: str | None = None
    faces: tuple = REFLECTING_FACES
    steady: str = 'single_shooting'
    _groups: dict = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.kind not in SYSTEM_KINDS:
            raise ValueError(f'system kind must be one of {SYSTEM_KINDS}')
        object.__setattr__(self, 'faces', _check_faces(self.faces, self.kind))
        if flowing._steady_arg(self.steady) != 'single_shooting' and self.kind != 'flowing':
            raise ValueError(f"steady={self.steady!r} is a flowing system's steady path; "
                             "a stagnant system takes steady='single_shooting'")
        if self.kind == 'stagnant':
            operators.check_stagnant_medium(self.medium)
            g = dict(sigma_a=np.array([float(self.medium['sigma_a'])]),
                     nu_sigma_f=np.array([float(self.medium['nu_sigma_f'])]),
                     u=0.0, G=1, chi_prompt=None)
            if self.loop_time_s is not None:
                raise ValueError('a stagnant system has no external loop')
        else:
            p = flowing._group_arrays(self.medium)
            if not p['u'] > 0:
                raise ValueError('a flowing system requires medium u > 0')
            g = dict(sigma_a=p['sigma_a'], nu_sigma_f=p['nu_sigma_f'],
                     u=p['u'], G=p['G'], chi_prompt=self.medium.get('chi_prompt'))
        operators.check_precursors(self.precursors)
        phi0 = np.asarray(self.phi0)
        if np.iscomplexobj(phi0):
            raise ValueError('phi0 must be real')
        phi0 = np.array(phi0, dtype=float)
        if phi0.ndim == 1:
            phi0 = phi0[None, :]
        if phi0.shape != (g['G'], self.mesh.n_cells) or not np.all(np.isfinite(phi0)):
            raise ValueError(f'phi0 must be finite with shape (G, n) = '
                             f'({g["G"]}, {self.mesh.n_cells})')
        phi0.setflags(write=False)
        object.__setattr__(self, 'phi0', phi0)
        lo, hi = spectra._band(self.verified_band_rad_s, 'verified_band_rad_s')
        object.__setattr__(self, 'verified_band_rad_s', (lo, hi))
        object.__setattr__(self, '_groups', g)

    @property
    def G(self) -> int:
        return self._groups['G']

    @property
    def reflecting(self) -> bool:
        """True for the default faces (reflecting on both sides)."""
        return self.faces == REFLECTING_FACES

    @property
    def n(self) -> int:
        return self.mesh.n_cells

    @property
    def C(self) -> int:
        return len(self.precursors)

    @property
    def u(self) -> float:
        return self._groups['u']

    @property
    def chi_prompt(self):
        return self._groups['chi_prompt']

    def group_values(self, key: str) -> np.ndarray:
        """(G,) sigma_a or nu_sigma_f of the (critical) medium."""
        return self._groups[key].copy()

    def scaled(self, c: float) -> 'NoiseSystem':
        """The same system with phi0 -> c phi0 (normalization checks)."""
        if not np.isfinite(c) or c <= 0:
            raise ValueError('scale must be finite and positive')
        return replace(self, phi0=c*self.phi0)

    def describe(self) -> dict:
        med = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
               for k, v in self.medium.items()}
        out = dict(
            name=self.name, kind=self.kind, n_cells=self.n,
            length_cm=float(self.mesh.length), groups=self.G,
            precursor_families=self.C,
            boundary=('reflecting' if self.reflecting else
                      dict(left=self.faces[0], right=self.faces[1])),
            loop_time_s=self.loop_time_s,
            return_fraction=(self.return_fraction if self.kind == 'flowing' else None),
            u_cm_s=self.u, medium=med,
            critical_sigma_a=_as_list(self._groups['sigma_a']),
            phi0_normalization=PHI0_NORMALIZATION,
            verified_band_rad_s=list(self.verified_band_rad_s),
            solver=('operators.noise_operator_reduced (precursor-eliminated '
                    'operator, one splu per omega, as run_case); backward '
                    'error against operators.noise_block'
                    if self.kind == 'stagnant' else
                    'flowing.coupled_block (FV, first-order upwind '
                    'precursors), one splu per omega (as solve_coupled, '
                    'run_case); backward error against the same block'),
            response='first-order linear response; no feedback')
        if self.steady != 'single_shooting':
            out['steady'] = self.steady      # the static reference's steady path (opt-in)
        return out


def _check_faces(faces, kind: str) -> tuple:
    """(left, right) face names of a system: a pair of strings; a flowing
    system takes 'reflecting' or 'zero_flux' per face (vacuum and robin are
    finite-volume faces with no exact steady reference: refused), a
    stagnant system reflecting faces only."""
    try:
        pair = tuple(faces)
    except TypeError:
        pair = ()
    if len(pair) != 2 or not all(isinstance(f, str) for f in pair):
        raise ValueError(f'faces must be a (left, right) pair of face names, got {faces!r}')
    for side, f in zip(('left', 'right'), pair):
        if f in ('vacuum', 'robin'):
            raise ValueError(f'{side} face {f!r} is refused: noise systems take '
                             f'{FLOWING_FACES} faces only (vacuum and robin have no '
                             'exact steady reference)')
        if f not in FLOWING_FACES:
            raise ValueError(f'{side} face {f!r} is unknown: noise systems take '
                             f'{FLOWING_FACES} faces')
    if kind == 'stagnant' and pair != REFLECTING_FACES:
        raise ValueError(f'a stagnant system is reflecting on both faces, got {pair}')
    return pair


def stagnant_system(mesh: Mesh1D, medium: dict, precursors: list[dict], *,
                    verified_band_rad_s, name: str | None = None) -> NoiseSystem:
    """1-group stagnant (u = 0) reflecting uniform critical system, phi0 =
    reference.static_flux (unit production), as run_case's stagnant path."""
    phi0 = reference.static_flux(mesh, medium)
    return NoiseSystem('stagnant', mesh, dict(medium), list(precursors), phi0,
                       verified_band_rad_s, name=name)


def flowing_system(mesh: Mesh1D, medium: dict, precursors: list[dict],
                   loop_time_s: float | None, return_fraction: float = 1.0, *,
                   verified_band_rad_s, sigma_a=None,
                   name: str | None = None, left: str = 'reflecting',
                   right: str = 'reflecting',
                   steady: str = 'single_shooting') -> NoiseSystem:
    """Flowing-fuel critical system (uniform medium): sigma_a (scanned to
    criticality unless supplied) and phi0 from
    flowing.static_reference_cell_averages, as run_case's flowing path.
    left / right: 'reflecting' (default) or 'zero_flux' faces, for the
    static reference and every noise solve (vacuum and robin refused).
    steady: the static reference's steady path, 'single_shooting' (default,
    unchanged) or 'multiple_shooting' (opt-in, multigroup only, for long or
    stiff slabs whose single-shooting state is refused as undetermined;
    passed to static_reference_cell_averages with its reach refusals; one
    group raises ValueError under it, never a fallback; recorded as
    NoiseSystem.steady). The noise solves are the FV solves either way."""
    faces = _check_faces((left, right), 'flowing')
    steady = flowing._steady_arg(steady)
    if steady == 'multiple_shooting':
        flowing._ms_multigroup_only(flowing._group_arrays(medium)['G'],
                                    'noise_sim.flowing_system')
    kw = {} if faces == REFLECTING_FACES else dict(left=faces[0], right=faces[1])
    if steady != 'single_shooting':
        kw['steady'] = steady
    static = flowing.static_reference_cell_averages(
        medium, precursors, mesh.length, loop_time_s, return_fraction, mesh,
        sigma_a=sigma_a, **kw)
    med = dict(medium, sigma_a=static['sigma_a'])
    phi0 = np.real(np.asarray(static['phi0']))
    return NoiseSystem('flowing', mesh, med, list(precursors), phi0,
                       verified_band_rad_s, loop_time_s, float(return_fraction),
                       name=name, faces=faces, steady=steady)


def system_from_case(case: dict) -> NoiseSystem:
    """The system of a loaded run_case case (config.load_case): its
    material, geometry and flowing section; the verified band is the case's
    gated frequency grid [min, max] (rad/s). The detector and perturbation
    sections of the case are not used (modes and detectors are given to
    kernel())."""
    from .noise import frequency_grid
    material, geometry = case['material']['config'], case['geometry']['config']
    if geometry.get('bc', 'reflecting') != 'reflecting':
        raise ValueError('only reflecting slab cases are supported')
    freq = case['noise_case']['config']['frequency']
    grid = frequency_grid(freq)                    # validates the unit (rad/s)
    band = (float(grid[0]), float(grid[-1]))
    m = slab_1d(geometry['length_cm'], geometry['n_cells'])
    medium, precursors = material['medium'], material['precursors']
    if case.get('flowing') is not None:
        flow = case['flowing']['config']
        return flowing_system(m, medium, precursors, flow['loop_time_s'],
                              flow['return_fraction'], verified_band_rad_s=band,
                              name=case['name'])
    return stagnant_system(m, medium, precursors, verified_band_rad_s=band,
                           name=case['name'])


# ---------------------------------------------------------------------------
# per-cell flowing systems (card TASK-20261201-01 R4a1, D1)
# ---------------------------------------------------------------------------

CELL_SYSTEM_CARD = 'card TASK-20261201-01 R4a1, D1'
CELL_KEYS = ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')
CELL_CRIT_RTOL = 1e-9        # ||A(0) x0|| / ||F x0|| (surrogate._KERNEL_CRIT_RTOL)
# the second criticality arm (card TASK-20261201-01 R4a0, owner ruling OQ-12 (b)): the
# componentwise backward error max_i |A(0) x0|_i / (|A(0)| |x0|)_i, 0/0 as 0
CELL_BACKWARD_RTOL = 2e-15


def _no_medium(what: str) -> ValueError:
    return ValueError(f'{what}: a per-cell system has no uniform medium (noise_sim.CellSystem; '
                      f'{CELL_SYSTEM_CARD}); read its per-cell arrays with cell_values(key)')


def refuse_cell_system(system, what: str) -> None:
    """ValueError naming CELL_SYSTEM_CARD when ``system`` is a CellSystem:
    the consumers that read a uniform medium (time_domain, at_power,
    decay_heat, gamma_noise, void_noise, noise_field, inverse.*,
    run_noise) refuse a per-cell system. No effect on any other object."""
    if isinstance(system, CellSystem):
        raise ValueError(f'{what} does not support a per-cell system (noise_sim.CellSystem; '
                         f'{CELL_SYSTEM_CARD}): only noise_sim.kernel, mode_responses, '
                         'Term.forcing, advected_omega_res and feedback.kernel, thermal_block, '
                         'augmented_block, thermal_omega_res and reactivity_coefficients '
                         '(production channels, no decay heat) take one')


def _absorption_cells(phi0: np.ndarray, shape, delta: np.ndarray, group: int) -> np.ndarray:
    """perturbations.absorption_source with a per-cell delta (n,): b_g =
    -delta_i shape_i phi0_g,i in the perturbed group, zero elsewhere (the
    same products in the same order)."""
    phi = np.asarray(phi0, dtype=complex)
    if phi.ndim == 1:
        phi = phi[None, :]
    G, n = phi.shape
    if not 0 <= group < G:
        raise ValueError('group index out of range')
    s = perturbations._shape_array(shape, n)
    d = np.asarray(delta, dtype=float)
    if d.shape != (n,) or not np.all(np.isfinite(d)):
        raise ValueError('a finite per-cell delta (n,) is required')
    b = np.zeros((G, n), dtype=complex)
    b[group] = -d*s*phi[group]
    return b


def _fission_forcing_cells(phi0: np.ndarray, shape, delta: np.ndarray, precursors,
                           chi_prompt) -> tuple[np.ndarray, np.ndarray]:
    """perturbations.fission_forcing with a per-cell delta (G, n) (delta_h,i
    the change of nu_sigma_f,h in cell i per unit shape): b_n,g = chi_p,g,i
    sum_h (1 - sum_k beta_kh) delta_h,i shape_i phi0_h,i and b_C,k = sum_h
    beta_kh delta_h,i shape_i phi0_h,i, chi_prompt (G,) or (G, n). The
    same products and the same row-by-row sum over h as fission_forcing."""
    phi = np.asarray(phi0, dtype=complex)
    if phi.ndim == 1:
        phi = phi[None, :]
    G, n = phi.shape
    s = perturbations._shape_array(shape, n)
    d = np.asarray(delta, dtype=float)
    if d.shape != (G, n) or not np.all(np.isfinite(d)):
        raise ValueError(f'a finite per-cell delta (G, n) = ({G}, {n}) is required')
    operators.check_precursors(precursors)
    betas, _ = flowing._precursor_arrays(precursors, G)       # (C, G)
    chi_p = flowing._chi_prompt_cells(chi_prompt, G, n)        # (G, n)
    pert = d*s*phi                                             # delta_h,i shape_i phi0_h,i
    prompt = (1.0-betas.sum(axis=0))[:, None]*pert
    total = prompt[0]
    for h in range(1, G):
        total = total+prompt[h]
    return perturbations._emit(chi_p, total), betas@pert


def _sha256_array(a) -> str:
    import hashlib
    b = np.ascontiguousarray(np.asarray(a, dtype='<f8'))
    return hashlib.sha256(b.tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class CellSystem:
    """A flowing critical state of a per-cell system (card TASK-20261201-01
    R4a1, D1): the per-cell finite-volume block of
    flowing.coupled_block_arrays (first-order upwind precursors at one salt
    speed u > 0, an external loop of delay loop_time_s returning
    return_fraction, or an open inlet with loop_time_s None), about which
    the noise response is linearized. Not a NoiseSystem: it has no uniform
    medium (``medium``, ``group_values`` and item access raise ValueError).

    Fields: mesh; D, v, sigma_a, nu_sigma_f the CRITICAL per-cell
    coefficients (scalar, per group, per cell or (G, n), under
    flowing._per_cell's rules; stored (G, n)); u (cm/s, > 0); precursors
    (flowing's families, per-group beta and chi); phi0 (G, n) real, the
    critical flux at unit production (PHI0_NORMALIZATION, integral
    nu_sigma_f phi0 dx = 1 with the critical nu_sigma_f); verified band
    (rad/s); loop_time_s (None: open inlet); return_fraction; scatter
    (None, (G, G) or per cell (G, G, n) scatter[to, from, cell]; stored
    (G, G, n)); chi_prompt ((G,) or (G, n); stored (G, n)); groups (G
    when the arrays leave it ambiguous, flowing._group_count); faces
    (left, right): 'reflecting' or 'zero_flux'; name; critical_residual
    (set by cell_system: ||A(0) x0|| / ||F x0||; None when not checked);
    critical_backward_error (set by cell_system: the componentwise
    backward error of x0 for A(0), surrogate._critical_measures; None when
    not checked); critical_arm (set by cell_system: 'ratio',
    'backward_error' or 'both', the measures within their bounds; None
    when not checked).

    The dataclass checks the arrays (finite, D and v > 0, sigma_a and
    nu_sigma_f >= 0, some fission), the layouts (flowing._group_count,
    _per_cell, _scatter_arg, _chi_prompt_cells), the precursors
    (operators.check_precursors, per-group beta and chi), the faces, the
    loop and phi0's shape; criticality and phi0 > 0 are checked by
    cell_system (a state of surrogate.lambda_mode or flowing_state)."""
    mesh: Mesh1D
    D: object
    v: object
    sigma_a: object
    nu_sigma_f: object
    u: float
    precursors: list
    phi0: np.ndarray
    verified_band_rad_s: tuple
    loop_time_s: float | None = None
    return_fraction: float = 1.0
    scatter: object = None
    chi_prompt: object = None
    groups: int | None = None
    faces: tuple = REFLECTING_FACES
    name: str | None = None
    critical_residual: float | None = None
    critical_backward_error: float | None = None
    critical_arm: str | None = None

    kind = 'flowing'

    def __post_init__(self):
        if not isinstance(self.mesh, Mesh1D):
            raise ValueError('mesh must be a msrnoise.mesh.Mesh1D')
        n = self.mesh.n_cells
        G = flowing._group_count(self.D, n, self.groups, self.scatter, self.precursors,
                                 self.chi_prompt)
        arrays = {}
        for key, positive in (('D', True), ('v', True), ('sigma_a', False),
                              ('nu_sigma_f', False)):
            a = np.array(flowing._per_cell(getattr(self, key), G, n, key), dtype=float)
            if not np.all(np.isfinite(a)) or np.any(a <= 0 if positive else a < 0):
                raise ValueError(f'{key} must be finite and '
                                 + ('positive' if positive else 'nonnegative'))
            arrays[key] = a
        if not np.any(arrays['nu_sigma_f'] > 0):
            raise ValueError('nu_sigma_f is zero in every group and cell: a per-cell critical '
                             'system needs fission')
        arrays['chi_prompt'] = np.array(flowing._chi_prompt_cells(self.chi_prompt, G, n),
                                        dtype=float)
        S = flowing._scatter_arg(self.scatter, G, n)
        if S.ndim == 2:
            S = np.repeat(S[:, :, None], n, axis=2)
        arrays['scatter'] = np.array(S, dtype=float)
        u = float(self.u)
        if not np.isfinite(u) or u <= 0:
            raise ValueError(f'a per-cell flowing system requires u > 0 (cm/s), got {self.u!r}')
        operators.check_precursors(self.precursors)
        flowing._precursor_arrays(self.precursors, G)          # per-group beta and chi
        if self.loop_time_s is not None:
            tau = float(self.loop_time_s)
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError(f'loop_time_s must be finite and > 0 or None (open inlet), '
                                 f'got {self.loop_time_s!r}')
            object.__setattr__(self, 'loop_time_s', tau)
        r = float(self.return_fraction)
        if not np.isfinite(r) or not 0 <= r <= 1:
            raise ValueError(f'return_fraction must lie in [0, 1], got {self.return_fraction!r}')
        object.__setattr__(self, 'faces', _check_faces(self.faces, 'flowing'))
        phi0 = np.asarray(self.phi0)
        if np.iscomplexobj(phi0):
            raise ValueError('phi0 must be real')
        phi0 = np.array(phi0, dtype=float)
        if phi0.ndim == 1:
            phi0 = phi0[None, :]
        if phi0.shape != (G, n) or not np.all(np.isfinite(phi0)):
            raise ValueError(f'phi0 must be finite with shape (G, n) = ({G}, {n})')
        for key, a in arrays.items():
            a.setflags(write=False)
            object.__setattr__(self, key, a)
        phi0.setflags(write=False)
        object.__setattr__(self, 'phi0', phi0)
        object.__setattr__(self, 'u', u)
        object.__setattr__(self, 'return_fraction', r)
        object.__setattr__(self, 'groups', int(G))
        object.__setattr__(self, 'precursors', list(self.precursors))
        lo, hi = spectra._band(self.verified_band_rad_s, 'verified_band_rad_s')
        object.__setattr__(self, 'verified_band_rad_s', (lo, hi))

    @property
    def G(self) -> int:
        return self.groups

    @property
    def n(self) -> int:
        return self.mesh.n_cells

    @property
    def C(self) -> int:
        return len(self.precursors)

    @property
    def reflecting(self) -> bool:
        return self.faces == REFLECTING_FACES

    @property
    def medium(self):
        raise _no_medium('CellSystem.medium')

    def group_values(self, key: str):
        raise _no_medium(f'CellSystem.group_values({key!r})')

    def __getitem__(self, key):
        raise _no_medium(f'CellSystem[{key!r}] (a per-cell system is not a medium dict)')

    def cell_values(self, key: str) -> np.ndarray:
        """A copy of a per-cell array: (G, n) for D, v, sigma_a, nu_sigma_f
        (critical) and chi_prompt; (G, G, n) for scatter."""
        if key not in CELL_KEYS+('scatter',):
            raise ValueError(f'cell_values: key must be one of {CELL_KEYS + ("scatter",)}, '
                             f'got {key!r}')
        return getattr(self, key).copy()

    def block(self, omega: float = 0.0):
        """flowing.coupled_block_arrays of the critical per-cell system at
        omega (csc; state order phi_1..phi_G, C_1..C_C per cell)."""
        return flowing.coupled_block_arrays(
            self.mesh, self.D, self.v, self.sigma_a, self.nu_sigma_f, self.u,
            self.precursors, omega, self.loop_time_s, self.return_fraction, self.scatter,
            self.faces[0], self.faces[1], groups=self.G, chi_prompt=self.chi_prompt)

    def scaled(self, c: float) -> 'CellSystem':
        """The same system with phi0 -> c phi0 (normalization checks)."""
        if not np.isfinite(c) or c <= 0:
            raise ValueError('scale must be finite and positive')
        return replace(self, phi0=c*self.phi0)

    def describe(self) -> dict:
        dx = np.asarray(self.mesh.cell_widths, dtype=float)
        cells = {}
        for key in CELL_KEYS+('scatter',):
            a = getattr(self, key)
            cells[key] = dict(shape=list(a.shape), sha256=_sha256_array(a),
                              min=float(a.min()), max=float(a.max()))
        prod = float(np.sum(self.nu_sigma_f*self.phi0*dx[None, :]))
        return dict(
            name=self.name, kind=self.kind, per_cell=True, n_cells=self.n,
            length_cm=float(self.mesh.length), groups=self.G,
            precursor_families=self.C,
            boundary=('reflecting' if self.reflecting else
                      dict(left=self.faces[0], right=self.faces[1])),
            loop_time_s=self.loop_time_s, return_fraction=self.return_fraction,
            u_cm_s=self.u, precursors=[{k: (np.asarray(v).tolist() if np.ndim(v) else v)
                                        for k, v in p.items()} for p in self.precursors],
            cell_arrays=cells,
            cell_arrays_note=('critical per-cell coefficients (G, n), scatter (G, G, n); '
                              'sha256 of the little-endian float64 C-order bytes'),
            production_of_phi0=prod, critical_residual=self.critical_residual,
            critical_residual_rtol=CELL_CRIT_RTOL,
            critical_backward_error=self.critical_backward_error,
            critical_backward_error_rtol=CELL_BACKWARD_RTOL,
            critical_arm=self.critical_arm,
            phi0_normalization=PHI0_NORMALIZATION,
            verified_band_rad_s=list(self.verified_band_rad_s),
            solver=('flowing.coupled_block_arrays (per-cell FV, first-order upwind '
                    'precursors), one splu per omega; backward error against the same '
                    'block'),
            response='first-order linear response; no feedback',
            card=CELL_SYSTEM_CARD)


def cell_system(state, *, verified_band_rad_s, name: str | None = None) -> CellSystem:
    """The CellSystem of a surrogate.StaticState (lambda_mode, flowing_state,
    static_state): the state's mesh, per-cell D, v, sigma_a, scatter,
    chi_prompt, u, precursors, faces and loop, the critical nu_sigma_f =
    state.nu_sigma_f_critical() (the unscaled one / k_FV) and phi0 =
    state.phi0 (unit production of the critical system, as
    PHI0_NORMALIZATION). ValueError (naming CELL_SYSTEM_CARD) unless phi0 >
    0 in every group and cell and the state is critical for that block by
    either of two measures (surrogate._critical_measures): the ratio
    ||A(0) x0|| / ||F x0|| <= CELL_CRIT_RTOL (1e-9; max norms; A(0) the
    steady block with the critical nu_sigma_f, x0 = (phi0, C0), F x0 =
    -B x0 / k with B the part linear in the unscaled nu_sigma_f, as
    surrogate.noise_kernel's check), or the componentwise backward error
    max_i |A(0) x0|_i / (|A(0)| |x0|)_i <= CELL_BACKWARD_RTOL (2e-15; 0/0
    as 0, x/0 as inf; card TASK-20261201-01 R4a0, OQ-12 (b)). The ratio's
    roundoff floor grows as the diffusion terms D/dx^2 (about 1e-9 at 64
    cells per slice of the P6d MSRE set, even for an exact eigenpair
    rounded to double); the backward-error arm accepts such a state once
    refined (surrogate.lambda_mode(refine=1)). Both values and the arm
    that passed ('ratio', 'backward_error', 'both') are stored on the
    system."""
    from . import surrogate     # lazy: surrogate is not a noise_sim dependency otherwise
    if not isinstance(state, surrogate.StaticState):
        raise ValueError('cell_system: state must be a msrnoise.surrogate.StaticState '
                         '(lambda_mode, flowing_state or static_state)')
    prob = state.problem
    k = float(state.k)
    if not np.isfinite(k) or k <= 0:
        raise ValueError(f'cell_system: the state\'s k = {k!r} is not finite and positive')
    phi0 = np.asarray(state.phi0, dtype=float)
    C0 = np.asarray(state.C0, dtype=float)
    if not np.all(np.isfinite(phi0)) or not np.all(np.isfinite(C0)):
        raise ValueError('cell_system: the state\'s phi0 and C0 must be finite')
    if not np.all(phi0 > 0):
        bad = np.argwhere(~(phi0 > 0))[0]
        raise ValueError(f'cell_system: phi0[{bad[0]}, {bad[1]}] = {phi0[bad[0], bad[1]]!r} is '
                         f'not positive: not the fundamental mode ({CELL_SYSTEM_CARD})')
    prec = [{key: (np.array(v) if np.ndim(v) else v) for key, v in p.items()}
            for p in prob['precursors']]
    system = CellSystem(state.mesh, prob['D'], prob['v'], prob['sigma_a'],
                        state.nu_sigma_f_critical(), prob['u'], prec, phi0,
                        verified_band_rad_s, prob['loop_time_s'], prob['return_fraction'],
                        prob['scatter'], prob['chi_prompt'], prob['groups'],
                        (prob['left'], prob['right']), name)
    G, n = system.G, system.n
    if C0.shape != (system.C, n):
        raise ValueError(f'cell_system: the state\'s C0 has shape {C0.shape}, expected '
                         f'(C, n) = ({system.C}, {n})')
    betas, _ = flowing._precursor_arrays(system.precursors, G)
    x0 = np.concatenate([phi0.ravel(), C0.ravel()])
    B = surrogate._fission_block(n, G, np.asarray(prob['nu_sigma_f'], dtype=float),
                                 system.chi_prompt, betas)
    res, cw = surrogate._critical_measures(system.block(0.0), B, k, x0)
    by_ratio, by_cw = res <= CELL_CRIT_RTOL, cw <= CELL_BACKWARD_RTOL
    if not (by_ratio or by_cw):
        raise ValueError(f'cell_system: the state is not critical for its per-cell block: '
                         f'||A(0) x0|| / ||F x0|| = {res:.3e} > {CELL_CRIT_RTOL:g} and the '
                         f'componentwise backward error {cw:.3e} > {CELL_BACKWARD_RTOL:g} '
                         f'({CELL_SYSTEM_CARD}; R4a0)')
    arm = 'both' if (by_ratio and by_cw) else ('ratio' if by_ratio else 'backward_error')
    return replace(system, critical_residual=res, critical_backward_error=cw, critical_arm=arm)


# ---------------------------------------------------------------------------
# shapes and modes
# ---------------------------------------------------------------------------

def _cell_edges(mesh: Mesh1D) -> tuple[np.ndarray, np.ndarray]:
    half = mesh.cell_widths/2
    return mesh.cell_centers-half, mesh.cell_centers+half


def _check_window(x_lo, x_hi, length: float, what: str) -> None:
    if not (np.isfinite(x_lo) and np.isfinite(x_hi) and 0 <= x_lo < x_hi <= length):
        raise ValueError(f'{what} window must satisfy 0 <= x_lo < x_hi <= L = {length} cm')


def _overlap(mesh: Mesh1D, x_lo: float, x_hi: float) -> np.ndarray:
    """Length of each cell inside [x_lo, x_hi] (cm): the cell width itself
    for a cell inside the window (edges within 1e-12 L), so the window [0, L]
    is the uniform volume average bit for bit; the clipped length for a
    cell the window cuts."""
    left, right = _cell_edges(mesh)
    tol = 1e-12*mesh.length
    inside = (left >= x_lo-tol) & (right <= x_hi+tol)
    cut = np.clip(np.minimum(right, x_hi)-np.maximum(left, x_lo), 0.0, None)
    return np.where(inside, mesh.cell_widths, cut)


@dataclass(frozen=True, eq=False)
class Shape:
    """Spatial factor of a perturbation, one value per cell. Build with
    uniform(), window(), gaussian(), advected() or explicit()."""
    kind: str = 'uniform'
    x_lo_cm: float | None = None
    x_hi_cm: float | None = None
    x0_cm: float | None = None
    width_cm: float | None = None
    values: np.ndarray | None = None

    def __post_init__(self):
        if self.kind not in SHAPE_KINDS:
            raise ValueError(f'shape kind must be one of {SHAPE_KINDS}')
        given = {k for k in ('x_lo_cm', 'x_hi_cm', 'x0_cm', 'width_cm', 'values')
                 if getattr(self, k) is not None}
        need = {'uniform': set(), 'advected': set(),
                'window': {'x_lo_cm', 'x_hi_cm'}, 'gaussian': {'x0_cm', 'width_cm'},
                'explicit': {'values'}}[self.kind]
        if given != need:
            raise ValueError(f'shape {self.kind!r} takes exactly {sorted(need)}')
        if self.kind == 'window' and not (np.isfinite(self.x_lo_cm) and np.isfinite(self.x_hi_cm)
                                          and 0 <= self.x_lo_cm < self.x_hi_cm):
            raise ValueError('window shape needs finite 0 <= x_lo < x_hi')
        if self.kind == 'gaussian' and not (np.isfinite(self.x0_cm)
                                            and np.isfinite(self.width_cm)
                                            and self.width_cm > 0):
            raise ValueError('gaussian shape needs a finite x0 and a positive width')
        if self.kind == 'explicit':
            v = np.asarray(self.values)
            v = np.array(v, dtype=complex if np.iscomplexobj(v) else float)
            if v.ndim != 1 or not v.size or not np.all(np.isfinite(v)):
                raise ValueError('explicit shape: one finite value per cell')
            if not np.any(v):      # +0.0, -0.0 and 0j are zero (TASK-20261025-01 B77)
                raise ValueError('explicit shape: every value is zero (a zero-forcing '
                                 'shape)')
            v.setflags(write=False)
            object.__setattr__(self, 'values', v)

    def cell_values(self, system: NoiseSystem, omega: float) -> np.ndarray:
        """One factor per cell at omega (real, or complex for advected and
        complex explicit shapes)."""
        m = system.mesh
        if self.kind == 'uniform':
            return perturbations.uniform_shape(m)
        if self.kind == 'window':
            _check_window(self.x_lo_cm, self.x_hi_cm, m.length, 'shape')
            return _overlap(m, self.x_lo_cm, self.x_hi_cm)/m.cell_widths
        if self.kind == 'gaussian':
            return perturbations.gaussian_bump(m, self.x0_cm, self.width_cm)
        if self.kind == 'advected':
            if system.kind != 'flowing':
                raise ValueError('an advected shape needs a flowing system (u > 0)')
            u = system.u
            return perturbations.advected_wave_shape(m, omega/u, u, omega)
        if self.values.shape != (m.n_cells,):
            raise ValueError(f'explicit shape has {self.values.size} values for '
                             f'{m.n_cells} cells')
        return self.values

    def describe(self) -> dict:
        d = dict(kind=self.kind)
        if self.kind == 'window':
            d.update(x_lo_cm=float(self.x_lo_cm), x_hi_cm=float(self.x_hi_cm),
                     cell_factor='overlap fraction of each cell')
        elif self.kind == 'gaussian':
            d.update(x0_cm=float(self.x0_cm), width_cm=float(self.width_cm),
                     definition='exp(-(x - x0)^2/(2 width^2)) at cell centers')
        elif self.kind == 'advected':
            d.update(definition='exp(-i omega x/u) at cell centers: a pattern '
                                'carried by the salt from the inlet x = 0, '
                                'exp(+i omega t) convention')
        elif self.kind == 'explicit':
            d.update(n_values=int(self.values.size),
                     complex=bool(np.iscomplexobj(self.values)))
        return d


def uniform() -> Shape:
    return Shape('uniform')


def window(x_lo_cm: float, x_hi_cm: float) -> Shape:
    return Shape('window', x_lo_cm=float(x_lo_cm), x_hi_cm=float(x_hi_cm))


def gaussian(x0_cm: float, width_cm: float) -> Shape:
    return Shape('gaussian', x0_cm=float(x0_cm), width_cm=float(width_cm))


def advected() -> Shape:
    return Shape('advected')


def explicit(values) -> Shape:
    return Shape('explicit', values=values)


def _groups_spec(groups, what: str):
    """Normalize a groups argument at construction: a group index (int, not
    bool) or a tuple of finite floats (one weight per group, checked
    against G when used)."""
    if isinstance(groups, (bool, np.bool_)):
        raise ValueError(f'{what}: groups must be a group index or one weight per group')
    if isinstance(groups, (int, np.integer)):
        return int(groups)
    try:
        w = tuple(float(v) for v in groups)
    except (TypeError, ValueError):
        raise ValueError(f'{what}: groups must be a group index or one weight '
                         'per group') from None
    if not w or not all(np.isfinite(w)) or not any(v != 0 for v in w):
        raise ValueError(f'{what}: group weights must be finite and not all zero')
    return w


def _weights(groups, G: int, what: str) -> np.ndarray:
    """Group weights (G,): an int g (weight 1 on group g) or one finite
    value per group."""
    if isinstance(groups, (int, np.integer)) and not isinstance(groups, bool):
        if not 0 <= groups < G:
            raise ValueError(f'{what}: group {groups} out of range for G = {G}')
        w = np.zeros(G)
        w[int(groups)] = 1.0
        return w
    w = np.asarray(groups, dtype=float)
    if w.shape != (G,) or not np.all(np.isfinite(w)) or not np.any(w != 0):
        raise ValueError(f'{what}: group weights must be one finite value per '
                         f'group (G = {G}), not all zero, or a group index')
    return w


@dataclass(frozen=True, eq=False)
class Term:
    """One perturbed quantity of a mode, per unit mode amplitude:
    kind 'absorption' | 'fission' | 'source'; shape; groups (a group index
    or one weight per group: the perturbed group(s) of sigma_a, the
    fissioning group(s) of nu_sigma_f, the group(s) the source emits in);
    unit 'relative' (delta X/X) or '1/cm' for cross sections, 'n/(cm^3 s)'
    for a source; coefficient: a real factor (per unit mode amplitude)."""
    kind: str
    shape: Shape = field(default_factory=uniform)
    groups: object = 0
    unit: str | None = None
    coefficient: float = 1.0

    def __post_init__(self):
        if self.kind not in TERM_KINDS:
            raise ValueError(f'term kind must be one of {TERM_KINDS}')
        if not isinstance(self.shape, Shape):
            raise ValueError('shape must be a Shape (uniform(), window(), ...)')
        unit = TERM_UNITS[self.kind][0] if self.unit is None else self.unit
        if unit not in TERM_UNITS[self.kind]:
            raise ValueError(f'{self.kind} amplitude unit must be one of '
                             f'{TERM_UNITS[self.kind]}')
        object.__setattr__(self, 'unit', unit)
        c = self.coefficient
        if isinstance(c, (complex, np.complexfloating)) or not np.isfinite(c) or c == 0:
            raise ValueError('term coefficient must be real, finite and nonzero')
        object.__setattr__(self, 'coefficient', float(c))
        object.__setattr__(self, 'groups', _groups_spec(self.groups, f'{self.kind} term'))

    def forcing(self, system: NoiseSystem, omega: float):
        """(b_n (G, n) complex, b_C (C, n) complex or None) per unit mode
        amplitude at omega. On a CellSystem a relative amplitude scales per
        cell (_forcing_cells)."""
        if isinstance(system, CellSystem):
            return self._forcing_cells(system, omega)
        G = system.G
        w = _weights(self.groups, G, f'{self.kind} term')
        shape = self.shape.cell_values(system, omega)
        if self.kind == 'source':
            b = np.zeros((G, system.n), dtype=complex)
            for g in np.flatnonzero(w):
                b[g] = self.coefficient*w[g]*shape
            return b, None
        key = 'sigma_a' if self.kind == 'absorption' else 'nu_sigma_f'
        if self.unit == RELATIVE:
            scale = system.group_values(key)
            zero = [int(g) for g in np.flatnonzero(w) if scale[g] == 0]
            if zero:
                raise ValueError(f'relative {self.kind} amplitude of group(s) '
                                 f'{zero}: {key} is 0 there (use 1/cm)')
        else:
            scale = np.ones(G)
        if self.kind == 'absorption':
            b = None
            for g in np.flatnonzero(w):
                t = perturbations.absorption_source(
                    system.phi0, shape, self.coefficient*w[g]*scale[g], int(g))
                b = t if b is None else b+t
            return b, None
        delta = self.coefficient*w*scale
        b_n, b_c = perturbations.fission_forcing(
            system.phi0, shape, delta, system.precursors, group=None,
            chi_prompt=system.chi_prompt)
        return b_n, (b_c if system.C else None)

    def _forcing_cells(self, system: 'CellSystem', omega: float):
        """Term.forcing on a per-cell system (card TASK-20261201-01 R4a1): a
        relative amplitude scales each cell by its own critical sigma_a or
        nu_sigma_f (delta X_g,i = coefficient w_g X_g,i shape_i); the
        fission forcing is perturbations.fission_forcing's with a per-cell
        delta and the system's per-cell chi_prompt (_fission_forcing_cells).
        A relative amplitude of a group whose X is 0 in every cell is a
        ValueError (use 1/cm)."""
        G, n = system.G, system.n
        w = _weights(self.groups, G, f'{self.kind} term')
        shape = self.shape.cell_values(system, omega)
        if self.kind == 'source':
            b = np.zeros((G, n), dtype=complex)
            for g in np.flatnonzero(w):
                b[g] = self.coefficient*w[g]*shape
            return b, None
        key = 'sigma_a' if self.kind == 'absorption' else 'nu_sigma_f'
        if self.unit == RELATIVE:
            scale = system.cell_values(key)
            zero = [int(g) for g in np.flatnonzero(w) if not np.any(scale[g] != 0)]
            if zero:
                raise ValueError(f'relative {self.kind} amplitude of group(s) {zero}: {key} '
                                 'is 0 in every cell there (use 1/cm)')
        else:
            scale = np.ones((G, n))
        if self.kind == 'absorption':
            b = None
            for g in np.flatnonzero(w):
                t = _absorption_cells(system.phi0, shape, self.coefficient*w[g]*scale[g], int(g))
                b = t if b is None else b+t
            return b, None
        delta = self.coefficient*w[:, None]*scale
        b_n, b_c = _fission_forcing_cells(system.phi0, shape, delta, system.precursors,
                                          system.chi_prompt)
        return b_n, (b_c if system.C else None)

    def describe(self) -> dict:
        return dict(kind=self.kind, perturbed=dict(
                        absorption='sigma_a', fission='nu_sigma_f',
                        source='external neutron source')[self.kind],
                    shape=self.shape.describe(),
                    groups=(self.groups if isinstance(self.groups, int)
                            else list(self.groups)),
                    unit=self.unit, unit_text=UNIT_TEXT[self.unit],
                    coefficient=self.coefficient)


@dataclass(frozen=True, eq=False)
class Mode:
    """One scalar noise process: the sum of its terms per unit amplitude
    (one shared amplitude unit)."""
    name: str
    terms: tuple

    def __post_init__(self):
        terms = tuple(self.terms)
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('mode name must be a nonempty string')
        if not terms or not all(isinstance(t, Term) for t in terms):
            raise ValueError('a mode needs at least one Term')
        if len({t.unit for t in terms}) != 1:
            raise ValueError(f'mode {self.name!r}: its terms must share one '
                             'amplitude unit (one scalar process)')
        object.__setattr__(self, 'terms', terms)

    @property
    def unit(self) -> str:
        return self.terms[0].unit

    def forcing(self, system: NoiseSystem, omega: float):
        """(b_n (G, n), b_C (C, n) or None): the sum of the terms' forcing."""
        b_n, b_c = None, None
        for t in self.terms:
            n_, c_ = t.forcing(system, omega)
            b_n = n_ if b_n is None else b_n+n_
            if c_ is not None:
                b_c = c_ if b_c is None else b_c+c_
        return b_n, b_c

    @property
    def advected(self) -> bool:
        """True when a term carries the advected shape."""
        return any(t.shape.kind == 'advected' for t in self.terms)

    def describe(self) -> dict:
        return dict(name=self.name, amplitude_unit=self.unit,
                    amplitude_unit_text=UNIT_TEXT[self.unit],
                    terms=[t.describe() for t in self.terms], advected=self.advected,
                    definition='forcing per unit amplitude of one scalar process')


def absorption_mode(name: str, shape: Shape | None = None, groups=0,
                    unit: str = RELATIVE, coefficient: float = 1.0) -> Mode:
    return Mode(name, (Term('absorption', shape or uniform(), groups, unit, coefficient),))


def fission_mode(name: str, shape: Shape | None = None, groups=0,
                 unit: str = RELATIVE, coefficient: float = 1.0) -> Mode:
    return Mode(name, (Term('fission', shape or uniform(), groups, unit, coefficient),))


def source_mode(name: str, shape: Shape | None = None, groups=0,
                coefficient: float = 1.0) -> Mode:
    return Mode(name, (Term('source', shape or uniform(), groups, SOURCE_UNIT,
                            coefficient),))


def combined_mode(name: str, *parts) -> Mode:
    """One mode from the terms of several modes or terms (a coherent
    multi-quantity perturbation)."""
    terms = []
    for p in parts:
        terms.extend(p.terms if isinstance(p, Mode) else [p])
    return Mode(name, tuple(terms))


# ---------------------------------------------------------------------------
# detectors
# ---------------------------------------------------------------------------

def _electronics(params):
    if params is None:
        return None
    if not isinstance(params, dict) or not params or set(params)-set(ELECTRONICS_KEYS):
        raise ValueError(f'electronics must be a nonempty dict with keys from {ELECTRONICS_KEYS}')
    p = {k: float(v) for k, v in params.items()}
    detector_mod.electronics_response(np.array([1.0]), **p)      # validates
    return p


@dataclass(frozen=True, eq=False)
class Detector:
    """Ideal in-core detector: kind 'uniform' | 'window' (x_lo_cm, x_hi_cm)
    | 'point' (x_cm); groups: a group index or one weight per group (None:
    group 0 for one group, required for G >= 2); normalization 'absolute'
    | 'own'; electronics: None or a dict of
    detector.electronics_response arguments (gain, time_constant_s,
    delay_s), applied only when given."""
    name: str
    kind: str = 'uniform'
    x_lo_cm: float | None = None
    x_hi_cm: float | None = None
    x_cm: float | None = None
    groups: object = None
    normalization: str = 'absolute'
    electronics: dict | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('detector name must be a nonempty string')
        if self.kind not in DETECTOR_KINDS:
            raise ValueError(f'detector kind must be one of {DETECTOR_KINDS}')
        given = {k for k in ('x_lo_cm', 'x_hi_cm', 'x_cm') if getattr(self, k) is not None}
        need = {'uniform': set(), 'window': {'x_lo_cm', 'x_hi_cm'},
                'point': {'x_cm'}}[self.kind]
        if given != need:
            raise ValueError(f'detector {self.kind!r} takes exactly {sorted(need)}')
        if self.kind == 'window' and not (np.isfinite(self.x_lo_cm) and np.isfinite(self.x_hi_cm)
                                          and 0 <= self.x_lo_cm < self.x_hi_cm):
            raise ValueError('window detector needs finite 0 <= x_lo < x_hi')
        if self.kind == 'point' and not (np.isfinite(self.x_cm) and self.x_cm >= 0):
            raise ValueError('point detector needs a finite x >= 0')
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f'normalization must be one of {NORMALIZATIONS}')
        object.__setattr__(self, 'electronics', _electronics(self.electronics))
        if self.groups is not None:
            object.__setattr__(self, 'groups',
                               _groups_spec(self.groups, f'detector {self.name!r}'))

    def group_weights(self, G: int) -> np.ndarray:
        if self.groups is None:
            if G != 1:
                raise ValueError(f'detector {self.name!r}: group weights are '
                                 f'required for G = {G} groups')
            return np.ones(1)
        return _weights(self.groups, G, f'detector {self.name!r}')

    def _functional(self, data: np.ndarray, mesh: Mesh1D) -> np.ndarray:
        """The spatial functional over the last (cell) axis."""
        if self.kind == 'uniform':
            return detector_mod.project({'type': 'uniform'}, data, mesh)
        if self.kind == 'window':
            _check_window(self.x_lo_cm, self.x_hi_cm, mesh.length, 'detector')
            ov = _overlap(mesh, self.x_lo_cm, self.x_hi_cm)
            return np.sum(data*ov, axis=-1)/ov.sum()
        return data[..., self.cell(mesh)]

    def cell(self, mesh: Mesh1D) -> int:
        """Point detector: the cell containing x (left <= x < right). A
        point within 1e-12 L of an interior face (the _overlap tolerance)
        belongs to the cell on its right, so a face typed as a decimal
        lands right whatever the roundoff of the mesh's edges (on a
        non-dyadic mesh the float edge and the typed face can differ by an
        ulp either way); x = L is the last cell."""
        x = self.x_cm
        if not (np.isfinite(x) and 0 <= x <= mesh.length):
            raise ValueError(f'point detector x = {x} cm outside [0, {mesh.length}]')
        _, right = _cell_edges(mesh)
        tol = 1e-12*mesh.length
        return min(int(np.searchsorted(right, x+tol, side='right')), mesh.n_cells-1)

    def _combine(self, field_: np.ndarray, system: NoiseSystem) -> np.ndarray:
        """sum_g w_g F[field_g]; field_ (..., G, n). A unit weight on one
        group is that group's functional bit for bit."""
        w = self.group_weights(system.G)
        y = None
        for g in np.flatnonzero(w):
            f = self._functional(field_[..., g, :], system.mesh)
            t = f if w[g] == 1.0 else w[g]*f
            y = t if y is None else y+t
        return y

    def steady(self, system: NoiseSystem) -> float:
        """y0: the detector functional of phi0 (no electronics)."""
        return float(np.real(self._combine(system.phi0, system)))

    def apply(self, system: NoiseSystem, delta_phi: np.ndarray, omega=None,
              y0: float | None = None) -> np.ndarray:
        """Detector output per mode from delta_phi (..., G, n): the
        normalization, then the electronics at omega (scalar or an array
        broadcasting against the leading axes) when the detector has them."""
        y = self._combine(np.asarray(delta_phi), system)
        if self.normalization == 'own':
            y0 = self.steady(system) if y0 is None else y0
            if not y0 > 0:
                raise ValueError(f'detector {self.name!r}: steady value y0 = {y0} '
                                 "is not positive ('own' normalization)")
            y = y/y0
        if self.electronics is not None:
            if omega is None:
                raise ValueError(f'detector {self.name!r} has electronics: omega required')
            y = y*self.electronics_factor(omega)
        return y

    def electronics_factor(self, omega) -> np.ndarray:
        """E(omega) = gain exp(-i omega delay)/(1 + i omega tau); 1 without
        electronics."""
        w = np.asarray(omega, dtype=float)
        if self.electronics is None:
            return np.ones(w.shape, dtype=complex)
        return detector_mod.electronics_response(w, **self.electronics)

    @property
    def display_name(self) -> str:
        return self.name if self.electronics is None else f'{self.name}+electronics'

    def unit(self) -> str:
        u = ('flux functional per unit production normalization (' + PHI0_NORMALIZATION
             + ')' if self.normalization == 'absolute'
             else 'delta y / y0 (dimensionless; y0 the same functional of phi0)')
        if self.electronics is not None:
            u += ' x electronics_response(' + ', '.join(
                f'{k}={v:g}' for k, v in self.electronics.items()) + ')'
        return u

    def describe(self, system: NoiseSystem | None = None) -> dict:
        d = dict(name=self.name, display_name=self.display_name, kind=self.kind,
                 normalization=self.normalization, unit=self.unit(),
                 electronics=None if self.electronics is None else dict(self.electronics),
                 groups=(None if self.groups is None else
                         self.groups if isinstance(self.groups, int)
                         else list(self.groups)),
                 model='ideal in-core detector (no transport to an ex-core '
                       'location, no counting statistics)')
        if self.kind == 'uniform':
            d['functional'] = 'volume average over the slab (detector.project)'
        elif self.kind == 'window':
            d.update(x_lo_cm=float(self.x_lo_cm), x_hi_cm=float(self.x_hi_cm),
                     functional='volume average over [x_lo, x_hi] (cell overlap weights)')
        else:
            d.update(x_cm=float(self.x_cm),
                     functional=('the cell containing x (left <= x < right; within '
                                 '1e-12 L of an interior face: the cell on its right; '
                                 'x = L: last cell)'))
        if system is not None:
            d['group_weights'] = self.group_weights(system.G).tolist()
            d['y0'] = self.steady(system)
            if self.kind == 'point':
                d['cell'] = self.cell(system.mesh)
        return d


# ---------------------------------------------------------------------------
# responses and kernels
# ---------------------------------------------------------------------------

def _backward_error(a, x: np.ndarray, b: np.ndarray) -> float:
    """Componentwise (Oettli-Prager) backward error, as run_case."""
    denominator = abs(a)@abs(x)+abs(b)
    residual = abs(a@x-b)
    return float(np.max(np.divide(residual, denominator,
                                  out=np.zeros_like(residual), where=denominator > 0)))


def _solve_stagnant(system: NoiseSystem, forcings, w: float):
    m, med, prec = system.mesh, system.medium, system.precursors
    n, C = system.n, system.C
    lu = splu(operators.noise_operator_reduced(m, med, prec, w))
    full_a = operators.noise_block(m, med, prec, w)
    s = 1j*w
    phis, cs, be = [], [], []
    for b_n, b_c in forcings:
        rhs = b_n[0]
        if b_c is not None:
            rhs = rhs+sum(p['lambda']*b_c[i]/(p['lambda']+s) for i, p in enumerate(prec))
        phi = lu.solve(rhs)
        if b_c is None:
            c = [p['beta']*med['nu_sigma_f']*phi/(p['lambda']+1j*w) for p in prec]
        else:
            c = [(p['beta']*med['nu_sigma_f']*phi+b_c[i])/(p['lambda']+1j*w)
                 for i, p in enumerate(prec)]
        b = np.zeros(n*(1+C), dtype=complex)
        b[:n] = b_n[0]
        if b_c is not None:
            b[n:] = np.asarray(b_c).ravel()
        be.append(_backward_error(full_a, np.concatenate([phi]+c), b))
        phis.append(phi[None, :])
        cs.append(np.array(c).reshape(C, n))
    return phis, cs, be


def _solve_flowing(system: NoiseSystem, forcings, w: float):
    m, G, n, C = system.mesh, system.G, system.n, system.C
    if isinstance(system, CellSystem):     # card TASK-20261201-01 R4a1: the per-cell block
        a = system.block(w)
    else:
        a = flowing.coupled_block(m, system.medium, system.precursors, w,
                                  system.loop_time_s, system.return_fraction,
                                  left=system.faces[0], right=system.faces[1])
    lu = splu(a)
    phis, cs, be = [], [], []
    for b_n, b_c in forcings:
        b = np.zeros(n*(G+C), dtype=complex)
        b[:n*G] = np.asarray(b_n).ravel()
        if b_c is not None:
            b[n*G:] = np.asarray(b_c).ravel()
        x = lu.solve(b)
        be.append(_backward_error(a, x, b))
        phis.append(x[:n*G].reshape(G, n))
        cs.append(x[n*G:].reshape(C, n))
    return phis, cs, be


def _check_modes(modes) -> tuple:
    modes = tuple(modes)
    if not modes or not all(isinstance(m, Mode) for m in modes):
        raise ValueError('modes must be a nonempty sequence of Mode')
    if len({m.name for m in modes}) != len(modes):
        raise ValueError('mode names must be unique')
    return modes


def mode_responses(system: NoiseSystem, modes, omega: float) -> dict:
    """The response of every mode at one omega (one factorization, reused):
    delta_phi (M, G, n), delta_c (M, C, n) complex cell averages per unit
    mode amplitude, backward_error (M,), forcing_n (M, G, n)."""
    w = _check_omega(omega)
    modes = _check_modes(modes)
    forcings = [m.forcing(system, w) for m in modes]
    solve = _solve_stagnant if system.kind == 'stagnant' else _solve_flowing
    phis, cs, be = solve(system, forcings, w)
    delta_phi = np.array(phis)
    if not np.all(np.isfinite(delta_phi)) or not np.all(np.isfinite(be)):
        raise FloatingPointError(f'non-finite noise solve at omega = {w}')
    return dict(omega=w, delta_phi=delta_phi, delta_c=np.array(cs),
                backward_error=np.array(be),
                forcing_n=np.array([f[0] for f in forcings]))


ADVECTED_EPS = 2e-2      # the shipped flowing rtol (card N5)


def advected_omega_res(system: NoiseSystem, eps: float = ADVECTED_EPS) -> dict | None:
    """The upper end of an advected mode's verified range (card N5):
    omega_res = sqrt(2 lambda u eps/dx), where the first-order upwind
    precursor error of a co-moving source, omega^2 dx/(2 lambda u), reaches
    eps; lambda the smallest precursor decay constant, u the salt speed, dx
    the largest cell width. Returns the bound with its inputs (None for a
    stagnant system; omega_res None, every omega unverified, for a flowing
    system without precursor families)."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    if system.kind != 'flowing':
        return None
    dx = float(system.mesh.cell_widths.max())
    lam = (float(min(p['lambda'] for p in system.precursors))
           if system.precursors else None)
    bound = None if lam is None else float(np.sqrt(2.0*lam*system.u*eps/dx))
    return dict(omega_res_rad_s=bound, eps=float(eps), lambda_per_s=lam,
                u_cm_s=float(system.u), dx_cm=dx,
                formula='omega_res = sqrt(2 lambda u eps/dx)',
                basis=('first-order upwind precursor error omega^2 dx/(2 lambda u) '
                       'of a co-moving source reaches eps (card N5); lambda the '
                       'smallest decay constant, dx the largest cell width'
                       if lam is not None else
                       'no precursor family: the N5 bound is undefined and '
                       'every omega of an advected mode is unverified'))


def kernel(system: NoiseSystem, modes, detectors, omega_rad_s) -> dict:
    """K[omega, detector, mode] per unit mode amplitude on omega_rad_s
    (finite, > 0), one factorization per omega reused for every mode.
    Returns omega_rad_s, f_hz (= omega/(2 pi)), K (F, D, M), y0 (D,) (each
    detector's steady value, before normalization), backward_error (F, M),
    below_verified_band / above_verified_band (F,), verified_band_rad_s,
    advected_above_omega_res (F, M) (True for a mode with an advected term
    at omega > omega_res; always False for other modes) with
    advected_omega_res (the bound and its inputs: advected_omega_res();
    None for a stagnant system), orientation, units (D x M strings), the
    mode, detector and system descriptions and spectra.conventions()."""
    f_hz, omega = spectra.frequency_axes(omega_rad_s)
    modes = _check_modes(modes)
    detectors = tuple(detectors)
    if not detectors or not all(isinstance(d, Detector) for d in detectors):
        raise ValueError('detectors must be a nonempty sequence of Detector')
    if len({d.name for d in detectors}) != len(detectors):
        raise ValueError('detector names must be unique')
    y0 = np.array([d.steady(system) for d in detectors])
    for d, v in zip(detectors, y0):
        if d.normalization == 'own' and not v > 0:
            raise ValueError(f'detector {d.name!r}: steady value y0 = {v} is '
                             "not positive ('own' normalization)")
        d.group_weights(system.G)
    K = np.empty((omega.size, len(detectors), len(modes)), dtype=complex)
    be = np.empty((omega.size, len(modes)))
    for k, w in enumerate(omega):
        r = mode_responses(system, modes, w)
        for j, d in enumerate(detectors):
            K[k, j] = d.apply(system, r['delta_phi'], w, y0[j])
        be[k] = r['backward_error']
    flags = spectra.band_flags(omega, system.verified_band_rad_s)
    res = advected_omega_res(system)
    adv = np.array([m.advected for m in modes])
    above = np.zeros((omega.size, len(modes)), dtype=bool)
    if adv.any():
        bound = res['omega_res_rad_s']
        above[:, adv] = True if bound is None else (omega > bound)[:, None]
    if res is not None:
        res = dict(res, modes=[m.name for m in modes if m.advected])
    units = [[f'({d.unit()}) per unit mode amplitude ({UNIT_TEXT[m.unit]})'
              for m in modes] for d in detectors]
    return dict(omega_rad_s=omega, f_hz=f_hz, K=K, y0=y0, backward_error=be,
                verified_band_rad_s=system.verified_band_rad_s, **flags,
                advected_above_omega_res=above, advected_omega_res=res,
                orientation='K[f, detector, mode], evaluated at omega_rad_s = 2 pi f_hz',
                units=units, modes=[m.describe() for m in modes],
                detectors=[d.describe(system) for d in detectors],
                system=system.describe(), conventions=spectra.conventions())


def spectra_from_kernel(result: dict, source_csd, noise_csd=None) -> dict:
    """spectra.detector_spectra on a kernel() result, with its omega grid
    and the system's verified band (flags); the kernel's per-mode
    advected_above_omega_res (F, M) and advected_omega_res are carried
    over unchanged."""
    out = spectra.detector_spectra(result['K'], result['omega_rad_s'], source_csd,
                                   noise_csd, result['verified_band_rad_s'])
    out['advected_above_omega_res'] = np.array(result['advected_above_omega_res'])
    out['advected_omega_res'] = result['advected_omega_res']
    return out
