"""Time-domain stepping of the finite-volume noise system (library of card
TASK-20261025-03, P1).

This module integrates the semi-discrete finite-volume noise system of
:mod:`msrnoise.noise_sim` by steady time stepping (Crank-Nicolson of record,
backward Euler as a first-order control), in deviation form about a steady
state, with the perturbation modes of :mod:`msrnoise.noise_sim`, an exact
loop delay, the ideal in-core detectors of the same module, the gain fit of
record and the discrete (warped) transfer kernel. Library only: no CLI, no
schema, no run artifacts; pure Python plus numpy/scipy (imports only numpy,
scipy and the msrnoise modules ``flowing``, ``operators``, ``noise_sim``,
``spectra``, ``mesh``, ``surrogate``/``transport`` allowed, ``synthesis`` only
for the record's BLAS-kernel name; ``feedback`` since TASK-20261027-03 P3).

Conventions
===========
* harmonic exp(+i omega t); a real signal is ``Re{amplitude exp(+i omega t)}``
  (CONVENTIONS.md);
* the spatial model, first-order upwind precursors included, IS the FV model
  of ``noise_sim`` exactly: its documented upwind damping and O(dx) error
  against the exact references are reproduced, not corrected; the verified
  band and the ``advected_above_omega_res`` flag are carried over into every
  record;
* prompt-only fission ``(1 - beta_T) nu_sigma_f`` on the neutron rows, the
  delayed births ``beta_ih nu_sigma_f`` on the precursor rows, exactly as the
  block builds them.

Semi-discrete system (card D1): the solver steps the deviation
``dx = x - x0`` of the block state ``x = (phi_1..phi_G, C_1..C_C)`` per cell::

    M d(dx)/dt + A0 dx + L[dx] = -dA(t) (x0 + dx) + q(t),

``A0`` the real block at omega = 0 and open inlet (``flowing.coupled_block``
or ``operators.noise_block``), ``M`` diagonal (``1/v_g`` on the neutron
rows, 1 on the precursor rows), ``L[dx](t)`` the exact loop term on the left
side, ``-(u/dx_0) r exp(-lambda_i tau) C_out,i(t - tau)`` on the inlet row of
family i. ``tau = 0``: the recycle is an entry of the step matrix;
``tau > 0``: ``dt = tau/m``, m a positive integer, and the delayed value
comes from a ring buffer of ``m + 1`` entries per family; the values at
t <= 0 come from a history callable. No interpolation of the history.

Bases (card D4): ``base='system'`` (default) is exactly the given
``noise_sim.NoiseSystem``, so the linearized solver is the time-domain form
of exactly the system ``noise_sim.kernel`` solves; ``base='fv_critical'``
(flowing only) rescales every nu_sigma_f by 1/k_FV with k_FV and phi0 from
``surrogate.lambda_mode`` and rebuilds the system (``dataclasses.replace``),
so ``noise_sim.kernel`` on the rebuilt system is its exact FV target. A
stagnant system has k_FV = 1 exactly: ``fv_critical`` returns the ``system``
base there.

Perturbations (card D5): one ``noise_sim.Mode`` and one amplitude law
(:class:`Sinusoid`, of record, or a vectorized callable ``a(t)``). The
per-cell perturbation of each term is ``coefficient * w_g * scale_g *
p_i(t)`` with ``scale`` as in ``Term.forcing``; ``p_i(t) = A Re(s_i
exp(+i omega t))`` for a cosine start, ``A Re(-i s_i exp(+i omega t))`` for a
sine start, ``s_i a(t)`` for a general law on real shapes and ``a(t -
x_i/u)`` for advected shapes with a law; a complex explicit shape takes
sinusoids only. Absorption adds +p to the group's sigma_a; fission
perturbs nu_sigma_f of the fissioning group in both places the block carries
it; a source term adds p to the neutron rows exactly linearly. The forcing
starts at t = 0 from the steady state (dx(0) = 0, zero history).

Detectors (card D6): ``noise_sim.Detector`` objects, applied to dphi(t) with
the base system (``own`` divided by the steady y0); a detector with
electronics raises ValueError.

Gain (card D8): ``fit_gain`` fits ``[cos(omega t), sin(omega t),
P_0..P_3(tau)]`` (tau in [-1, 1] over the window, P the Legendre
polynomials) with ``numpy.linalg.lstsq(..., rcond=None)``; with a and b the
cosine and sine coefficients, ``Y = a - i b`` and ``K_TD = Y exp(-i
phase_s)/A`` (cosine start: Y/A; sine start: (b + i a)/A). Reported with it:
the trend coefficients c_0..c_3, the residual rms over |Y|, and the settle
indicator ``|K_1 - K_2|/|K_TD|`` of the same fit on the window's two halves.

Discrete kernel (card D9): for a sinusoid sampled at the step times and
``tau = m dt`` the periodic CN response is
``X = [A0 + i omega' M + L(omega)]^{-1} B(omega)`` with the core warp
``omega' = (2/dt) tan(omega dt/2)`` and the loop entries at the true omega;
``B`` the ``Term.forcing`` sum of the mode at omega.

Records (card D11): every public result carries a ``record`` dict: inputs,
base, k_FV, scheme, N, dt, m, t_s, window, steps, wall time, the
``noise_sim`` flags at omega, and the environment. Invalid input raises
``ValueError`` (card R-1).

Temperature feedback (card TASK-20261027-03 P3, D8; ``msrnoise.feedback``)
==========================================================================
Keyword-only ``feedback=None`` (a ``feedback.FeedbackModel``) on
:func:`from_noise_system`, :func:`integrate`, :func:`gain`,
:func:`discrete_kernel` and :func:`settle_time`. A system built with
``from_noise_system(..., feedback=fb)`` carries fb, and the other functions
use it when called with ``feedback=None``; a different model at call time
on such a system raises. Without a model anywhere, every function is the
landed solver, unchanged. With a model the solver steps the augmented
semi-discrete system ``z = (dx, theta)``, ``theta = (T_0..T_{n_T-1},
Gamma_0..Gamma_{n_T-1})`` in K::

    M_a dz/dt + A_a z + L_a[z](t) + N(z, t) = f(t),

``A_a = [[A0, B_T], [-P, T(0)]]`` the closed-loop block of
``feedback.augmented_block`` at omega = 0 without loop entries (real),
``M_a = diag(M, 1)`` (the thermal rows in feedback's rate form: each row
divided by its node heat capacity), ``L_a`` the precursor loop and the
thermal inlet entry ``-Wc/(w_0 M_f) r_T T_out(t - tau_L)`` (the same
tau_L and ring index m), and ``N`` the bilinear terms: ``(dA_m(t) +
dA_T(theta)) dx`` on the neutron and precursor rows and ``-(rate_j/Pi0)
sum_{i in N_j} sum_g dnu_sigma_f,g,i(t, theta) dphi_g,i dx_i`` on the
thermal rows (rate_j = gamma P0/(w_j M_f), (1 - gamma) P0/(w_j M_g)).
Crank-Nicolson (backward Euler the control); each step's implicit system
is solved by chord-Newton with one splu per step of ``M_a/dt + theta_s (A_a
+ J_N(z_pred))`` (``z_pred = 2 z_k - z_{k-1}``, ``z_0`` at the first step),
converged when the scaled increment ``s_j = max(|d dx|_inf/|x0|_inf, |d
theta|_inf/dT_core) <= 1e-12``, or ``<= 1e-10`` with ``s_j > s_{j-1}/2``,
at most 30 increments (else ValueError naming the step, time and
increment); ``linear=True`` drops N (one factorization per run). With every
reactivity coefficient exactly 0.0 (the zero short-circuit) the neutron run
is the landed one, bit for bit, the temperatures are stepped after it by
the same scheme, and the settle rule, window and fit are the landed ones.
Settle with feedback: ``t_s = max(10 T, 20 T_c, 10 T_th)``, ``T_th =
max(M_g/hA, M_f/(Wc + hA))`` (stagnant: ``Wc -> K_s``); the gain fit adds
one ``(-1)^k`` column (k the step index; owner ruling of 2026-10-27,
TASK-20261025-03 I-1). The inlet-temperature mode
(``feedback.InletTemperatureMode``, flowing systems) takes a Sinusoid or a
law ``a(t)`` in K: the forcing ``Wc/(w_0 M_f) a(t)`` on the first salt row;
:func:`sampled_law` makes a law of a sampled record.

Per-cell systems (card TASK-20261025-03 P3a, D-P3.1 to D-P3.4)
==============================================================
:func:`from_static_state` drives a per-cell (multi-region, multigroup) FV
system given as a ``surrogate.StaticState`` (``lambda_mode``,
``static_state``, ``flowing_state``): ``base='fv_critical'``, ``k_fv =
state.k``, ``phi0 = state.phi0``, the steady precursors ``state.C0``, ``A0``
the real ``flowing.coupled_block_arrays`` of ``state.problem`` with
``nu_sigma_f/k`` at omega = 0 and open inlet, the problem's loop, ``M`` =
``1/v`` per group and cell (1 on the precursor rows). It refuses a state
that is not critical for that operator (``||(A0 + L(0)) x0||_inf > 1e-9
||F x0||_inf``) and any feedback model. Its modes are :class:`CellMode`
(absorption, fission or source, real (G, n) values per unit amplitude) and
its detectors :class:`CellDetector` (``y = sum w dphi``, absolute); each
kind is refused on the other constructor's systems. ``integrate``,
``gain``, ``discrete_kernel``, ``forcing_at``, ``step_size``,
``settle_time`` and ``fit_gain`` take them otherwise unchanged (the fit
of ``gain`` is the landed one, without the (-1)^k column; ``fit_gain(...,
step=dt)`` on the returned window samples adds it). Settle rule: D7's
with the system's ``L/u`` and loop, except ``u == surrogate.STAGNANT_U``
exactly with an open inlet, which takes the stagnant rule ``T_c =
1/lambda_min``; the record names the rule (``settle_rule``). The records
carry no advected flag and ``verified_band_rad_s: null``.

Linear velocity modes (card TASK-20261025-03 P4a, D-P4.1, D-P4.2)
================================================================
:class:`VelocityMode` ``(k='advected', velocity_form='advective',
loop_transit='unmodulated')`` is the fuel-speed perturbation ``u -> u + du
exp(-i k x)`` of TASK-20261025-06 as a source mode of a flowing
:func:`from_noise_system` system; its amplitude is ``du`` in cm/s. ``k =
'advected'`` means ``omega/u`` (the true omega), a finite number is taken as
given, and ``k = 0.0`` with ``'modulated'`` is the circuit-wide flow-rate
change. The forcing per unit amplitude is ``B`` of :func:`velocity_source`:
``perturbations.velocity_forcing_fv(mesh, phi0, C0, 1.0, precursors, u,
nu_sigma_f, k=, omega=, loop_time_s=, return_fraction=, velocity_form=,
loop_transit=)`` on the base system's own steady state (``C0`` the block's
own solve of its precursor rows with the loop at omega = 0, on the rebuilt
system for ``fv_critical``), ``b_C`` on the precursor rows and ``(u/dx_0)
q_in,i`` added on row 0 of family i (as ``flowing.solve_coupled``'s
``source_inlet``). With a :class:`Sinusoid` and ``linear=True`` the forcing
is ``A Re(phase_s B exp(+i omega t))`` (no dA: one factorization per run);
:func:`discrete_kernel` and ``gain(..., linear=True)`` take the mode.
Refused (ValueError): a per-cell or stagnant system; a feedback model; a
general law ``a(t)``; ``linear=False`` (a fluid-carried ``du`` has no
consistent nonlinear 1-D state, BENCHMARKS "Velocity forcing options",
caveat D3), except for the circuit-wide change below; every refusal of
``velocity_forcing_fv``.

Nonlinear circuit-wide flow-rate change (card TASK-20261025-03 P4b, D-P4.3 to D-P4.5)
==================================================================================
``VelocityMode(0.0, loop_transit='modulated')`` (either velocity_form: one
system) with ``linear=False`` steps ``u(t) = u0 (1 + a p(t))``, uniform over
core and loop, without linearizing; the amplitude is ``du`` in cm/s, ``a =
du/u0``, ``|a| < 1``; ``p`` is the cosine or sine of a :class:`Sinusoid`'s
start, or ``p = 1`` for a :class:`FlowStep`; ``u = u0`` before t = 0 (the
steady state and the steady history)::

    M d(dx)/dt + A0 dx + eps(t) A_u (x0 + dx) + Lam(t) = extra(t),

``eps = a p(t)``, ``A_u`` the u0-proportional entries of ``A0`` (on every
family's precursor rows ``+u0/dx_j`` on the diagonal, ``-u0/dx_j`` on the
sub-diagonal; on a tau = 0 loop also the recycle entry ``-(u0/dx_0) r``),
``x0 = (phi0, C0)`` with P4a's ``C0``, and on a delayed loop, on the inlet
row of family i, ``Lam_i(t) = -(r/dx_0)[u(t) exp(-lambda_i tau(t))
(C0_i,out + dC_i,out(t - tau(t))) - u0 exp(-lambda_i tau0) C0_i,out]``,
``tau(t)`` the realized loop time of the fluid entering at t. Fluid clock:
``s(t) = int_0^t u/u0 dt'`` (``s = t`` for t <= 0); steps uniform in s,
``ds = step_size(td, omega, N)`` (``tau0/m``) or ``ds = tau0/m`` with
``m=``; ``t_k = k ds + delta_k`` with ``s(t_k) = k ds`` solved by a
bracketed Newton iteration to ``1e-14 max(k ds, ds)``. The fluid entering
at ``t_k`` left the outlet at ``t_(k-m)`` exactly, so P1's ring buffer
holds unchanged, the loop time is ``tau_k = tau0 + delta_k - delta_(k-m)``
and the decay ``exp(-lambda_i tau_k)``. Crank-Nicolson over ``[t_k,
t_(k+1)]`` with the operator at both ends (backward Euler the control), one
splu per step. With a = 0 every ``delta_k`` is 0.0: the step times are P1's
``k ds`` bit for bit and dx stays exactly 0. ``linear=True`` is P4a's
source mode on the uniform step. Refused (ValueError): ``|a| >= 1``, a
``dt=`` argument, both or neither of ``N`` and ``m``, ``m`` on a tau = 0
loop, a FlowStep with ``N`` or anywhere else, an open inlet, and the P4a
refusals (per-cell, stagnant, feedback, a general law).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import numbers
import os
import platform
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import flowing, noise_sim, operators, spectra
from . import density_void as _dv
from . import feedback as _fbm
from . import perturbations as _perturbations
from .mesh import Mesh1D
from .transport import loop_transfer as _loop_transfer
from .noise_sim import Detector, Mode, NoiseSystem
from .surrogate import lambda_mode as _lambda_mode
from .surrogate import STAGNANT_U as _STAGNANT_U, StaticState as _StaticState

__all__ = ['TimeDomainSystem', 'LoopData', 'Sinusoid', 'from_noise_system',
           'step_size', 'settle_time', 'integrate', 'fit_gain', 'gain',
           'discrete_kernel', 'AugmentedSystem', 'augmented_system',
           'forcing_at', 'sampled_law', 'from_static_state', 'CellMode',
           'CellDetector', 'VelocityMode', 'velocity_source', 'FlowStep']

# The step, settle and window rule of record (card D7):
_SETTLE_PERIODS = 10.0        # t_s >= 10 T
_SETTLE_TAU_FACTOR = 20.0     # t_s >= 20 T_c
_WINDOW_PERIODS = 10.0        # the fit window is 10 T long
_DECIMATE_MAX = 100000        # the whole run stored decimated to this many samples
_TAU_INT_RTOL = 1e-12         # the explicit dt/tau integer tolerance (R-1)

# Feedback (card TASK-20261027-03 P3, D8):
_SETTLE_THERMAL_FACTOR = 10.0  # t_s >= 10 T_th
_CHORD_MAX = 30               # chord increments per step, at most
_CHORD_TOL = 1e-12            # converged: scaled increment <= 1e-12, or
_CHORD_FLOOR = 1e-10          # <= 1e-10 and more than half the previous one
_ALT_STEP_RTOL = 1e-6         # window samples on the step grid (the (-1)^k column)
_SAMPLED_LAW_TOL = 1e-9       # sampled_law: |t fs - k| <= 1e-9


# ---------------------------------------------------------------------------
# environment record (card D11)
# ---------------------------------------------------------------------------

_THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                'BLIS_NUM_THREADS')


def _cpu_model() -> str:
    try:
        with open('/proc/cpuinfo') as fh:
            for line in fh:
                if 'model name' in line:
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return ''


def environment() -> dict:
    """The environment record (card D11): versions, the OpenBLAS runtime
    core of ``msrnoise.synthesis._blas_kernel()`` and the six thread
    variables; refreshed on every call."""
    try:
        from .synthesis import _blas_kernel
        blas = tuple(None if v is None else str(v) for v in _blas_kernel())
    except Exception as exc:                # best effort; a record never raises
        blas = (None, f'{type(exc).__name__}: {exc}')
    import scipy
    return dict(python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, blas_kernel=list(blas),
                cpu_model=_cpu_model(), cpu_count=os.cpu_count(),
                thread_variables={k: os.environ.get(k) for k in _THREAD_VARS})


# ---------------------------------------------------------------------------
# small validators (card R-1)
# ---------------------------------------------------------------------------

def _positive_omega(omega, what: str) -> float:
    w = float(omega)
    if not (math.isfinite(w) and w > 0):
        raise ValueError(f'{what}: omega must be finite and > 0 '
                         f'(omega <= 0 or not finite refused), got {omega!r}')
    return w


def _check_scheme(scheme) -> str:
    if scheme not in ('cn', 'be'):
        raise ValueError(f"scheme must be 'cn' or 'be', got {scheme!r}")
    return scheme


def _check_N(N, what: str = 'N') -> int:
    if isinstance(N, (bool, np.bool_)):
        raise ValueError(f'{what} must be an integer >= 16, got {N!r}')
    try:
        n = int(N)
    except (TypeError, ValueError):
        raise ValueError(f'{what} must be an integer >= 16, got {N!r}') from None
    if n != N:
        raise ValueError(f'{what} must be an integer >= 16, got {N!r}')
    if n < 16:
        raise ValueError(f'{what} must be >= 16 (the samples per period of '
                         f'the step rule), got {n}')
    return n


def _check_detectors(detectors, td=None) -> tuple:
    """The detector tuple without electronics (card D6, R-1). With td: a
    per-cell system (from_static_state) takes CellDetector objects only,
    a from_noise_system system noise_sim.Detector objects only (card
    TASK-20261025-03 D-P3.2)."""
    try:
        dets = tuple(detectors)
    except TypeError:
        raise ValueError('detectors must be a sequence of '
                         'msrnoise.noise_sim.Detector') from None
    cells = td is not None and td.cells is not None
    for d in dets:
        if isinstance(d, CellDetector):
            if td is not None and not cells:
                raise ValueError(f'detector {d.name!r} is a CellDetector, which only a '
                                 'per-cell system built by from_static_state takes; '
                                 'this system was built by from_noise_system (use '
                                 'noise_sim.Detector)')
            if cells:
                _require_cell_shape(td, d.weights, f'CellDetector {d.name!r} weights')
            continue
        if cells and isinstance(d, Detector):
            raise ValueError(f'detector {d.name!r} is a noise_sim.Detector, which a '
                             'per-cell system built by from_static_state refuses: use '
                             'CellDetector (a noise_sim.Detector needs from_noise_system)')
        if not isinstance(d, Detector):
            raise ValueError(f'detectors must be Detector objects, got {d!r}')
        if d.electronics is not None:
            raise ValueError(f'detector {d.name!r} has electronics, which is '
                             'refused in the time domain (card OQ-13): apply '
                             'its E(omega) after the gain fit')
    return dets


# ---------------------------------------------------------------------------
# the loop pieces (card D1, D3)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class LoopData:
    """The loop entries of the semi-discrete system (card D1, D3): per
    precursor family i the (inlet row, last-cell column) entry of the block,
    ``coeff_i = -(u/dx_0) r exp(-lambda_i tau)`` (real, the time-domain
    coefficient; the e^{-i omega tau} phase of L(omega) enters only in
    :func:`discrete_kernel`). ``tau_s = None`` for an open inlet;
    ``delayed = tau_s > 0`` (a ring-buffer delay of ``m = tau/dt`` step
    times in :func:`integrate`), False for tau_s = 0 (the entry belongs to
    the step matrix)."""
    tau_s: float | None
    return_fraction: float
    rows: tuple
    cols: tuple
    coeff: np.ndarray

    @property
    def delayed(self) -> bool:
        return self.tau_s is not None and self.tau_s > 0.0


def _loop_data(ns: NoiseSystem) -> LoopData | None:
    if ns.loop_time_s is None:
        return None
    u = ns.u
    if not (math.isfinite(u) and u > 0):
        raise ValueError('a loop needs a finite positive salt speed u > 0')
    n, G = ns.mesh.n_cells, ns.G
    tau = float(ns.loop_time_s)
    if not (math.isfinite(tau) and tau >= 0):
        raise ValueError(f'loop_time_s must be finite and >= 0, got {tau!r}')
    r = float(ns.return_fraction)
    if not (math.isfinite(r) and 0.0 <= r <= 1.0):
        raise ValueError('return_fraction must be finite in [0, 1]')
    rows, cols, coeff = [], [], []
    for i, p in enumerate(ns.precursors):
        decay = float(p['lambda'])
        if not (math.isfinite(decay) and decay > 0):
            raise ValueError('precursor lambda must be finite and positive')
        coeff.append(-(u/float(ns.mesh.cell_widths[0]))*r*math.exp(-decay*tau))
        rows.append((G + i)*n)
        cols.append((G + i)*n + (n - 1))
    return LoopData(tau, r, tuple(int(v) for v in rows),
                    tuple(int(v) for v in cols),
                    np.asarray(coeff, dtype=float))


def _loop_matrix(loop: LoopData | None, ns: NoiseSystem,
                 omega: float) -> sp.csc_matrix:
    """L(omega) of the loop (card F2-F3, D9): the value
    ``-(u/dx_0) r exp(-(lambda + i omega) tau)`` at the (inlet row, last-cell
    column) entry of family i, with the same last bits as the coupled
    block's own entries; the zero matrix without a loop."""
    N = ns.mesh.n_cells*(ns.G + ns.C)
    if loop is None:
        return sp.csc_matrix((N, N))
    rates0 = ns.u/float(ns.mesh.cell_widths[0])
    vals = [-rates0 * _loop_transfer(omega, float(p['lambda']),
                                     loop.tau_s, loop.return_fraction)
            for p in ns.precursors]
    data = np.asarray(vals, dtype=complex)
    return sp.csc_matrix((data, (np.asarray(loop.rows, dtype=np.int64),
                                 np.asarray(loop.cols, dtype=np.int64))),
                         shape=(N, N)).tocsc()


# ---------------------------------------------------------------------------
# D1/D4: the semi-discrete system
# ---------------------------------------------------------------------------

def _real_csc(a: sp.csc_matrix, what: str) -> sp.csc_matrix:
    """The real part of a block asserted exactly real, stored as a real csc
    matrix (card D1)."""
    a = a.tocsc()
    data = np.asarray(a.data)
    if not np.iscomplexobj(data):
        raise ValueError(f'{what}: the block must be complex; the real/imag '
                         'assertion expects a complex dtype, got '
                         f'{a.dtype!r}')
    if np.any(data.imag != 0):
        raise ValueError(f'{what}: the imaginary part is not exactly zero; '
                         'the block at omega=0 must be real')
    out = sp.csc_matrix((data.real.copy(), a.indices.copy(), a.indptr.copy()),
                        shape=a.shape)
    out.eliminate_zeros()
    return out


@dataclasses.dataclass(frozen=True)
class TimeDomainSystem:
    """The semi-discrete FV noise system in deviation form (card D1, D4),
    built by :func:`from_noise_system`.

    Attributes (card D11): ``noise_system`` the base ``NoiseSystem`` (the
    given one, or rebuilt for ``base='fv_critical'``; the mode forcing and
    the ``own`` detectors are taken on it), ``mesh``, ``A0`` the real csc
    block at omega = 0 and open inlet, ``M`` the real diagonal mass matrix,
    ``loop`` the :class:`LoopData` (None without a loop), ``phi0`` (G, n)
    the steady flux of the base system (unit production), ``base`` and
    ``k_fv``, plus the cached block pieces ``chi_p`` (G, n) and ``betas``
    (C, G).

    A per-cell system (card TASK-20261025-03 P3a, :func:`from_static_state`)
    has ``noise_system = None`` and ``cells`` its :class:`_CellSystem` (the
    ``surrogate.StaticState``, its steady precursors ``C0``, the loop data
    and the settle rule); ``cells`` is None on a :func:`from_noise_system`
    system."""
    noise_system: NoiseSystem | None
    mesh: Mesh1D
    base: str
    k_fv: float
    phi0: np.ndarray
    A0: sp.csc_matrix
    M: sp.csc_matrix
    loop: LoopData | None
    chi_p: np.ndarray
    betas: np.ndarray
    # card TASK-20261027-03 P3: the feedback model the system was built
    # with (None: the landed solver) and its AugmentedSystem
    feedback: object = dataclasses.field(default=None, repr=False)
    augmented: object = dataclasses.field(default=None, repr=False)
    # card TASK-20261025-03 P3a: the per-cell system (from_static_state)
    cells: object = dataclasses.field(default=None, repr=False)

    # the active base: the NoiseSystem, or the per-cell system's data
    _sys = property(lambda self: (self.noise_system if self.cells is None
                                  else self.cells))
    G = property(lambda self: self._sys.G)
    n = property(lambda self: self.mesh.n_cells)
    C = property(lambda self: self._sys.C)
    u = property(lambda self: self._sys.u)
    faces = property(lambda self: self._sys.faces)
    n_state = property(lambda self: self.mesh.n_cells
                       * (self._sys.G + self._sys.C))

    def describe(self) -> dict:
        if self.cells is not None:
            return self.cells.describe(self)
        out = dict(base=self.base, k_fv=self.k_fv, G=self.G, C=self.C,
                   n_cells=self.n, n_state=self.n_state, u_cm_s=self.u,
                   faces=list(self.faces),
                   loop_time_s=(None if self.loop is None
                                else self.loop.tau_s),
                   loop_return_fraction=(None if self.loop is None
                                         else self.loop.return_fraction),
                   verified_band_rad_s=[float(v) for v in
                                        self.noise_system.verified_band_rad_s])
        if self.feedback is not None:
            out['feedback'] = self.augmented.describe()
        return out

    def loop_matrix(self, omega: float) -> sp.csc_matrix:
        """L(omega), the loop entries of the block at omega (card F2-F3,
        D9)."""
        return _loop_matrix(self.loop, self._sys, omega)

    def perturb_matrix(self, delta_sigma, delta_nu) -> sp.csc_matrix:
        """dA(t) as a sparse csc on the flux columns (card D4, D5):
        ``+delta_sigma`` on the group's own phi diagonal and the fission
        deltas of nu_sigma_f in both places the block carries them
        (``-chi_p,g (1 - beta_h) dnu_h`` on the neutron rows and
        ``-beta_ih dnu_h`` on the precursor rows). ``delta_sigma``,
        ``delta_nu``: (G, n) real per-cell arrays (zeros allowed)."""
        n, G, C = self.n, self.G, self.C
        dsa = np.asarray(delta_sigma, dtype=float)
        dnu = np.asarray(delta_nu, dtype=float)
        if dsa.shape != (G, n) or dnu.shape != (G, n):
            raise ValueError('delta_sigma and delta_nu must have shape (G, n) '
                             f'= ({G}, {n})')
        N = n*(G + C)
        births = [float(self.betas[:, h].sum()) for h in range(G)]
        chi = self.chi_p
        inner = np.arange(n)
        rows, cols, vals = [], [], []
        for g in range(G):                      # absorption, the own diagonal
            wr = np.flatnonzero(dsa[g] != 0.0)
            if wr.size:
                rows.append(g*n + inner[wr])
                cols.append(g*n + inner[wr])
                vals.append(dsa[g][wr])
        for h in range(G):                      # fission: prompt and births
            if not np.any(dnu[h] != 0.0):
                continue
            f_prompt = -(1.0 - births[h])
            for g in range(G):
                v = f_prompt*chi[g]*dnu[h]
                wr = np.flatnonzero(v != 0.0)
                if wr.size:
                    rows.append(g*n + inner[wr])
                    cols.append(h*n + inner[wr])
                    vals.append(v[wr])
            for i in range(C):
                v = -float(self.betas[i, h])*dnu[h]
                wr = np.flatnonzero(v != 0.0)
                if wr.size:
                    rows.append((G + i)*n + inner[wr])
                    cols.append(h*n + inner[wr])
                    vals.append(v[wr])
        if not rows:
            return sp.csc_matrix((N, N))
        return sp.csc_matrix((np.concatenate(vals),
                              (np.concatenate(rows).astype(np.int64),
                               np.concatenate(cols).astype(np.int64))),
                             shape=(N, N)).tocsc()


def _per_cell_groups(value, G: int, n: int):
    """A per-group coefficient as (G, n) when the group count equals the
    cell count (G = n >= 2): a 1-D length-n array is then ambiguous to
    surrogate.lambda_mode's per-cell layout and raises NRH 8's ValueError,
    so it is repeated over the cells here. Otherwise the value is passed as
    given, which leaves those calls bit for bit unchanged."""
    a = np.asarray(value, dtype=float)
    if a.ndim == 1 and a.size == G and G == n and n > 1:
        return np.repeat(a[:, None], n, axis=1)
    return value


def from_noise_system(system: NoiseSystem, *, base: str = 'system',
                      feedback: object = None) -> TimeDomainSystem:
    """Build the :class:`TimeDomainSystem` of a ``noise_sim.NoiseSystem``
    (card D1, D4).

    base: ``'system'`` (default, exactly the given system) or
    ``'fv_critical'`` (flowing only: nu_sigma_f/k_FV and phi0 from
    ``surrogate.lambda_mode``, the block on the rebuilt medium; a stagnant
    system returns the system base there, k_fv = 1.0, not a refusal). The
    per-group coefficients go to lambda_mode as (G, n) when G = n >= 2,
    where a 1-D length-n array is ambiguous, and as given otherwise.
    Unknown base: ValueError.

    feedback (keyword-only; card TASK-20261027-03 P3): a
    ``feedback.FeedbackModel``, set up on the base system (the rebuilt one
    for ``fv_critical``, so the channels and the power map see its medium
    and phi0) and carried by the result with its :class:`AugmentedSystem`;
    every refusal of ``feedback`` (card R-1) is a ValueError here. The
    bases of record with feedback are ``fv_critical`` (flowing) and
    ``system`` (stagnant): exact discrete steady states (D5). None (the
    default): the landed system. A model with decay heat
    (``FeedbackModel.decay_heat``, card TASK-20261111-01 P4) is refused:
    ValueError; so is one with a plant (card TASK-20261027-03 P6b) or a
    separate heat transport (``ThermalModel.heat_speed_cm_s``,
    ``heat_loop_time_s``; card TASK-20261027-03 P7, D13), and one with salt
    expansion, void feedback (``density_void.VoidChannels``) or a
    ``density_void.ChannelSet`` (card TASK-20261211-02 DV1, DV2, DV3,
    OQ-6); an attributed mode (``density_void.AttributedMode``) and a
    pressure mode (``density_void.PressureMode``) are refused by every run.
    """
    noise_sim.refuse_cell_system(system, 'time_domain.from_noise_system')
    if base not in ('system', 'fv_critical'):
        raise ValueError(f"base must be 'system' or 'fv_critical', got {base!r}")
    if not isinstance(system, NoiseSystem):
        raise ValueError('system must be a msrnoise.noise_sim.NoiseSystem')
    if feedback is not None and not isinstance(feedback, _fbm.FeedbackModel):
        raise ValueError('feedback must be a msrnoise.feedback.FeedbackModel '
                         f'or None, got {feedback!r}')
    _refuse_frequency_domain_feedback(feedback)
    ns = system
    k_fv = 1.0
    medium = ns.medium
    phi0 = ns.phi0
    if base == 'fv_critical' and ns.kind != 'flowing':
        # a stagnant system has k_FV = 1 exactly: the fv_critical base IS
        # the system base (A0, M, phi0 bitwise equal), so the label is the
        # given base, not fv_critical (card D4)
        base = 'system'
    if base == 'fv_critical' and ns.kind == 'flowing':
        p = flowing._group_arrays(medium)
        n = ns.mesh.n_cells
        G = int(p['G'])
        st = _lambda_mode(ns.mesh,
                          _per_cell_groups(p['D'], G, n),
                          _per_cell_groups(p['v'], G, n),
                          _per_cell_groups(p['sigma_a'], G, n),
                          _per_cell_groups(p['nu_sigma_f'], G, n),
                          list(ns.precursors), u=p['u'],
                          scatter=(p['scatter'] if np.any(p['scatter'])
                                   else None),
                          chi_prompt=p['chi_prompt'], groups=G,
                          left=ns.faces[0], right=ns.faces[1],
                          loop_time_s=ns.loop_time_s,
                          return_fraction=(ns.return_fraction
                                           if ns.loop_time_s is not None
                                           else 1.0))
        k_fv = float(st.k)
        med = dict(medium)
        # a new array: the caller's medium and its group tables stay as given
        med['nu_sigma_f'] = np.asarray(p['nu_sigma_f'], dtype=float)/k_fv
        # card D4: the mode forcing, the own detectors and noise_sim.kernel
        # must see this medium and this phi0, not the reference system
        ns = dataclasses.replace(
            ns, medium=med,
            phi0=np.array(st.phi0, dtype=float, copy=True))
        medium = ns.medium
        phi0 = ns.phi0
    if ns.kind == 'flowing':
        block = flowing.coupled_block(ns.mesh, medium, list(ns.precursors),
                                      0.0, None, 1.0, left=ns.faces[0],
                                      right=ns.faces[1])
        p = flowing._group_arrays(medium)
        n = ns.mesh.n_cells
        G = ns.G
        m_vals = np.concatenate([np.repeat(1.0/p['v'][g], n) for g in range(G)]
                                + [np.ones(n*ns.C)])
        chi_p = np.repeat(p['chi_prompt'][:, None], n, axis=1)
        betas = flowing._precursor_arrays(ns.precursors, G)[0]
    else:
        block = operators.noise_block(ns.mesh, medium, list(ns.precursors), 0.0)
        n = ns.mesh.n_cells
        m_vals = np.concatenate([np.repeat(1.0/ns.medium['v'], n),
                                 np.ones(n*ns.C)])
        chi_p = np.ones((1, n))
        betas = flowing._precursor_arrays(ns.precursors, 1)[0]
    A0 = _real_csc(block, 'A0')
    M = sp.diags(m_vals, 0, format='csc')
    d = M.diagonal()
    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        raise ValueError('the mass matrix M must be finite and positive')
    loop = _loop_data(ns)
    td = TimeDomainSystem(ns, ns.mesh, base, k_fv, phi0, A0, M, loop,
                          chi_p, betas)
    if feedback is None:
        return td
    return dataclasses.replace(td, feedback=feedback,
                               augmented=_build_augmented(td, feedback))


# ---------------------------------------------------------------------------
# TASK-20261025-03 P3a: per-cell systems (from_static_state, CellMode,
# CellDetector)
# ---------------------------------------------------------------------------

_KERNEL_CRIT_RTOL = 1e-9      # ||(A0 + L(0)) x0||_inf <= 1e-9 ||F x0||_inf (D-P3.1)
_CELL_KINDS = ('absorption', 'fission', 'source')
_SETTLE_RULE_STAGNANT = ('stagnant limit (u == surrogate.STAGNANT_U exactly, open '
                         'inlet): T_c = 1/lambda_min (0 without families); t_s = '
                         'max(10 T, 20 T_c)')
_SETTLE_RULE_FLOWING = ('D7: T_c = max(tau + L/u (closed loop) or L/u (open inlet), '
                        '1/lambda_min); t_s = max(10 T, 20 T_c)')
_CELL_FLAGS_NOTE = ('a per-cell system (from_static_state) has no verified band of a '
                    'noise_sim system and no advected shape (card D-P3.4)')


def _cell_array(values, what: str) -> np.ndarray:
    """A real, finite 2-D float array (read-only copy) of a CellMode or
    CellDetector; ValueError otherwise (card C-R1)."""
    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        raise ValueError(f'{what} must be real, got dtype {arr.dtype}')
    if arr.dtype == bool or arr.dtype.kind not in 'iuf':
        raise ValueError(f'{what} must be a real numeric (G, n) array, got dtype '
                         f'{arr.dtype}')
    if arr.ndim != 2:
        raise ValueError(f'{what} must have shape (G, n), got shape {arr.shape!r}')
    out = np.array(arr, dtype=float)
    if not np.all(np.isfinite(out)):
        raise ValueError(f'{what} must be finite (a non-finite value found)')
    out.setflags(write=False)
    return out


def _array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<f8').tobytes()).hexdigest()


@dataclasses.dataclass(frozen=True, eq=False)
class CellMode:
    """One per-cell perturbation of a per-cell system (card TASK-20261025-03
    D-P3.2), per unit amplitude: ``kind`` 'absorption' (``values`` the
    change of sigma_a, 1/cm), 'fission' (the change of the critical
    system's nu_sigma_f, 1/cm, in both places the block carries it, as
    :meth:`TimeDomainSystem.perturb_matrix`) or 'source' (the neutron
    source on the neutron rows, exactly linear). ``values`` real, finite,
    (G, n) (the shape is checked against the system at use). Accepted only
    by a :func:`from_static_state` system; a ``noise_sim.Mode`` is refused
    there and a CellMode on a :func:`from_noise_system` system."""
    kind: str
    values: np.ndarray
    name: str | None = None

    def __post_init__(self):
        if self.kind not in _CELL_KINDS:
            raise ValueError(f'CellMode kind must be one of {_CELL_KINDS}, got '
                             f'{self.kind!r}')
        if self.name is not None and not isinstance(self.name, str):
            raise ValueError(f'CellMode name must be a str or None, got {self.name!r}')
        object.__setattr__(self, 'values',
                           _cell_array(self.values, f'CellMode {self.kind} values'))

    def describe(self) -> dict:
        return dict(kind='cell_mode', term=self.kind, name=self.name,
                    shape=[int(v) for v in self.values.shape],
                    abs_sum=float(np.abs(self.values).sum()),
                    values_sha256=_array_sha256(self.values))


@dataclasses.dataclass(frozen=True, eq=False)
class CellDetector:
    """A per-cell detector of a per-cell system (card TASK-20261025-03
    D-P3.2): ``y = sum_g,i weights[g, i] dphi[g, i]``, absolute (never
    divided by a steady value). ``weights`` real, finite, (G, n) (checked
    against the system at use). Accepted only by a :func:`from_static_state`
    system; a ``noise_sim.Detector`` is refused there and a CellDetector on
    a :func:`from_noise_system` system."""
    weights: np.ndarray
    name: str | None = None

    def __post_init__(self):
        if self.name is not None and not isinstance(self.name, str):
            raise ValueError(f'CellDetector name must be a str or None, got '
                             f'{self.name!r}')
        object.__setattr__(self, 'weights',
                           _cell_array(self.weights, 'CellDetector weights'))

    def describe(self) -> dict:
        return dict(kind='cell_detector', name=self.name, units='absolute',
                    shape=[int(v) for v in self.weights.shape],
                    abs_sum=float(np.abs(self.weights).sum()),
                    weights_sha256=_array_sha256(self.weights))


@dataclasses.dataclass(frozen=True, eq=False)
class _CellSystem:
    """The per-cell system's data (internal; card D-P3.1): the attributes
    the loop pieces read (mesh, G, C, u, precursors, loop_time_s,
    return_fraction), the faces, the state, its steady precursors C0, the
    settle rule (D-P3.3) and the criticality residual."""
    state: object
    mesh: Mesh1D
    G: int
    C: int
    u: float
    faces: tuple
    precursors: tuple
    loop_time_s: float | None
    return_fraction: float
    C0: np.ndarray
    nu_sigma_f_critical: np.ndarray
    stagnant_limit: bool
    critical_residual: float = math.nan
    kind: str = 'cells'

    @property
    def settle_rule(self) -> str:
        return _SETTLE_RULE_STAGNANT if self.stagnant_limit else _SETTLE_RULE_FLOWING

    def describe(self, td) -> dict:
        rec = self.state.record
        static = {}
        for key in ('kind', 'surrogate_sha256', 'm', 'k_fv', 'residual_forward'):
            if key in rec and (rec[key] is None
                               or isinstance(rec[key], (str, int, float))):
                static[key] = rec[key]
        return dict(constructor='from_static_state', base=td.base, k_fv=td.k_fv,
                    G=self.G, C=self.C, n_cells=td.n, n_state=td.n_state,
                    u_cm_s=self.u, faces=list(self.faces),
                    loop_time_s=self.loop_time_s,
                    loop_return_fraction=(None if self.loop_time_s is None
                                          else self.return_fraction),
                    verified_band_rad_s=None, stagnant_limit=self.stagnant_limit,
                    settle_rule=self.settle_rule,
                    critical_residual=self.critical_residual,
                    critical_rule=('||(A0 + L(0)) x0||_inf <= 1e-9 ||F x0||_inf, '
                                   'x0 = (phi0, C0), F x0 the prompt fission and '
                                   'precursor production of nu_sigma_f/k'),
                    static_state=static)


def from_static_state(state, *, feedback: object = None) -> TimeDomainSystem:
    """Build the :class:`TimeDomainSystem` of a per-cell (multi-region,
    multigroup) finite-volume system given as a ``surrogate.StaticState``
    (``lambda_mode``, ``static_state``, ``flowing_state``; card
    TASK-20261025-03 P3a, D-P3.1).

    ``base = 'fv_critical'``, ``k_fv = state.k``, ``phi0 = state.phi0``, the
    steady precursors ``state.C0`` (``td.cells.C0``); ``A0`` the real csc
    ``flowing.coupled_block_arrays`` of ``state.problem`` with
    ``nu_sigma_f/k`` at omega = 0 and open inlet; the loop data from the
    problem's ``loop_time_s`` and ``return_fraction``; ``M`` diagonal
    (``1/v`` per group and cell on the neutron rows, 1 on the precursor
    rows). Modes are :class:`CellMode`, detectors :class:`CellDetector`.
    Settle rule (D-P3.3): D7's, except that ``problem['u'] ==
    surrogate.STAGNANT_U`` exactly with an open inlet takes the stagnant
    rule ``T_c = 1/lambda_min``. The records carry no advected flag and
    ``verified_band_rad_s: null`` (D-P3.4). No feedback.

    ValueError: not a StaticState; a non-finite or non-positive k; phi0 not
    finite or not positive in every group and cell; C0 not finite or of
    another shape; ``||(A0 + L(0)) x0||_inf > 1e-9 ||F x0||_inf`` (x0 =
    (phi0, C0), L(0) the state's loop at omega = 0, F x0 the prompt fission
    and precursor production of the critical system; the rule of
    ``surrogate.noise_kernel``, rebuilt here); ``feedback`` not None."""
    noise_sim.refuse_cell_system(state, 'time_domain.from_static_state')
    if not isinstance(state, _StaticState):
        raise ValueError('from_static_state: state must be a msrnoise.surrogate.'
                         'StaticState (lambda_mode, static_state or flowing_state), '
                         f'got {type(state).__name__}')
    if feedback is not None:
        raise ValueError('from_static_state: a per-cell system takes no feedback '
                         'model (card TASK-20261025-03 D-P3.1); feedback must be None')
    prob = state.problem
    mesh = state.mesh
    if not isinstance(mesh, Mesh1D):
        raise ValueError('from_static_state: the state\'s mesh must be a '
                         'msrnoise.mesh.Mesh1D')
    n = mesh.n_cells
    G = int(prob['groups'])
    precursors = tuple(dict(p) for p in prob['precursors'])
    C = len(precursors)
    k = float(state.k)
    if not (math.isfinite(k) and k > 0):
        raise ValueError(f'from_static_state: the state\'s k = {k!r} must be finite '
                         'and positive')
    phi0 = np.array(state.phi0, dtype=float)
    C0 = np.array(state.C0, dtype=float)
    if phi0.shape != (G, n) or not np.all(np.isfinite(phi0)):
        raise ValueError(f'from_static_state: phi0 must be finite with shape (G, n) '
                         f'= ({G}, {n}), got shape {phi0.shape!r}')
    if not np.all(phi0 > 0):
        bad = np.argwhere(~(phi0 > 0))[0]
        raise ValueError('from_static_state: phi0 is not positive in every group and '
                         f'cell: phi0[{bad[0]}, {bad[1]}] = {float(phi0[bad[0], bad[1]])!r} '
                         '(not the fundamental mode)')
    if C0.shape != (C, n) or not np.all(np.isfinite(C0)):
        raise ValueError(f'from_static_state: C0 must be finite with shape (C, n) = '
                         f'({C}, {n}), got shape {C0.shape!r}')
    u = float(prob['u'])
    nu_crit = np.asarray(prob['nu_sigma_f'], dtype=float)/k
    left, right = prob['left'], prob['right']
    block = flowing.coupled_block_arrays(mesh, prob['D'], prob['v'], prob['sigma_a'],
                                         nu_crit, u, list(precursors), 0.0, None, 1.0,
                                         prob['scatter'], left, right, groups=G,
                                         chi_prompt=prob['chi_prompt'])
    A0 = _real_csc(block, 'A0')
    v = flowing._per_cell(prob['v'], G, n, 'v')
    m_vals = np.concatenate([1.0/v[g] for g in range(G)] + [np.ones(n*C)])
    M = sp.diags(m_vals, 0, format='csc')
    d = M.diagonal()
    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        raise ValueError('the mass matrix M must be finite and positive')
    chi_p = np.array(flowing._chi_prompt_cells(prob['chi_prompt'], G, n), dtype=float)
    betas = flowing._precursor_arrays(list(precursors), G)[0]
    loop_time_s = prob['loop_time_s']
    rf = float(prob['return_fraction'])
    cells = _CellSystem(state=state, mesh=mesh, G=G, C=C, u=u, faces=(left, right),
                        precursors=precursors,
                        loop_time_s=(None if loop_time_s is None else float(loop_time_s)),
                        return_fraction=rf, C0=C0, nu_sigma_f_critical=nu_crit,
                        stagnant_limit=bool(u == _STAGNANT_U and loop_time_s is None))
    loop = _loop_data(cells)
    td = TimeDomainSystem(None, mesh, 'fv_critical', k, phi0, A0, M, loop, chi_p,
                          betas, cells=cells)
    # D-P3.1: x0 = (phi0, C0) is a steady state of the operator the solver
    # steps, A0 + L(0) (the state's loop at omega = 0), relative to F x0
    x0 = np.concatenate([phi0.ravel(), C0.ravel()])
    full = (A0 + _real_of(_loop_matrix(loop, cells, 0.0), 'L(0)')).tocsc()
    zero = np.zeros((G, n))
    fx0 = _deviation_forcing(td, zero, nu_crit, zero)
    den = float(np.abs(fx0).max())
    res = float(np.abs(full@x0).max())/den if den > 0 else math.inf
    if not res <= _KERNEL_CRIT_RTOL:
        raise ValueError('from_static_state: the state is not critical for its '
                         f'operator: ||(A0 + L(0)) x0||_inf / ||F x0||_inf = {res:.3e} '
                         f'> {_KERNEL_CRIT_RTOL:g} (the steady block with nu_sigma_f/k '
                         'and the state\'s loop must annihilate x0 = (phi0, C0))')
    return dataclasses.replace(td, cells=dataclasses.replace(cells,
                                                             critical_residual=res))


def _require_cell_shape(td: TimeDomainSystem, arr: np.ndarray, what: str) -> None:
    if arr.shape != (td.G, td.n):
        raise ValueError(f'{what} must have shape (G, n) = ({td.G}, {td.n}), got '
                         f'{arr.shape!r}')


# ---------------------------------------------------------------------------
# TASK-20261025-03 P4a: linear velocity modes (VelocityMode, velocity_source)
# ---------------------------------------------------------------------------

_VELOCITY_FORMS = ('advective', 'conservative')       # flowing.VELOCITY_FORMS
_LOOP_TRANSITS = ('unmodulated', 'modulated')         # flowing.LOOP_TRANSITS
_C0_RULE = ('C0 = -splu(A_CC) (A_Cp phi0), A_CC and A_Cp the precursor rows of '
            'A0 + L(0) of the base system (the block\'s own steady precursors; the '
            'rebuilt system for fv_critical)')
_B_RULE = ('B = (b_n, b_C) of perturbations.velocity_forcing_fv at delta_u = 1.0, '
           'plus (u/dx_0) q_in,i on row 0 of family i (flowing.solve_coupled\'s '
           'source_inlet)')


@dataclasses.dataclass(frozen=True, eq=False)
class VelocityMode:
    """A linear fuel-speed perturbation mode (card TASK-20261025-03 P4a,
    D-P4.1): ``u -> u + du exp(-i k x) exp(+i omega t)``, amplitude ``du`` in
    cm/s, as a source mode of a flowing :func:`from_noise_system` system.

    ``k``: ``'advected'`` (default; ``omega/u`` at the true omega, the
    pattern carried by the salt) or a finite real number in rad/cm taken as
    given (``k = 0.0`` with ``loop_transit='modulated'`` is the circuit-wide
    flow-rate change). ``velocity_form``: ``'advective'`` (default) or
    ``'conservative'``; ``loop_transit``: ``'unmodulated'`` (default) or
    ``'modulated'`` (needs a loop; refused at use otherwise, by
    ``perturbations.velocity_forcing_fv``). Linear only (OQ-20): a
    nonlinear run is refused (BENCHMARKS, "Velocity forcing options",
    caveat D3), except for the circuit-wide flow-rate change (k = 0.0,
    'modulated'), which ``integrate``/``gain`` with ``linear=False`` step on
    the fluid clock (card P4b). ValueError on an unknown option or an
    invalid k."""
    k: object = 'advected'
    velocity_form: str = 'advective'
    loop_transit: str = 'unmodulated'
    name: str | None = None

    def __post_init__(self):
        k = self.k
        if isinstance(k, str):
            if k != 'advected':
                raise ValueError("VelocityMode k must be 'advected' (omega/u) or a "
                                 f'finite real number in rad/cm, got {k!r}')
        else:
            if isinstance(k, (bool, np.bool_)) or not isinstance(k, numbers.Real):
                raise ValueError("VelocityMode k must be 'advected' (omega/u) or a "
                                 f'finite real number in rad/cm, got {k!r}')
            kf = float(k)
            if not math.isfinite(kf):
                raise ValueError('VelocityMode k must be finite (rad/cm), '
                                 f'got {k!r}')
            object.__setattr__(self, 'k', kf)
        if self.velocity_form not in _VELOCITY_FORMS:
            raise ValueError(f'VelocityMode velocity_form must be one of '
                             f'{_VELOCITY_FORMS}, got {self.velocity_form!r}')
        if self.loop_transit not in _LOOP_TRANSITS:
            raise ValueError(f'VelocityMode loop_transit must be one of '
                             f'{_LOOP_TRANSITS}, got {self.loop_transit!r}')
        if self.name is not None and not isinstance(self.name, str):
            raise ValueError(f'VelocityMode name must be a str or None, '
                             f'got {self.name!r}')

    @property
    def advected(self) -> bool:
        return isinstance(self.k, str)

    @property
    def circuit_wide(self) -> bool:
        """True for the circuit-wide flow-rate change: k exactly 0.0 and a
        modulated loop transit (the mode of card P4b)."""
        return (not self.advected) and self.k == 0.0 \
            and self.loop_transit == 'modulated'

    def wavenumber(self, omega: float, u: float) -> float:
        """k in rad/cm at omega: ``omega/u`` for ``'advected'``, else k."""
        if self.advected:
            return float(omega)/float(u)
        return float(self.k)

    def describe(self) -> dict:
        return dict(kind='velocity_mode', name=self.name,
                    k=(self.k if self.advected else float(self.k)),
                    velocity_form=self.velocity_form,
                    loop_transit=self.loop_transit,
                    amplitude='du in cm/s (absolute)')


def _is_flow_run(mode, linear) -> bool:
    """True for the nonlinear run of the circuit-wide flow-rate change (card
    TASK-20261025-03 P4b, D-P4.3): a VelocityMode with k exactly 0.0 and
    loop_transit 'modulated', and linear exactly False (a bool)."""
    return (isinstance(mode, VelocityMode) and mode.circuit_wide
            and isinstance(linear, (bool, np.bool_)) and not bool(linear))


def _velocity_refusals(td: TimeDomainSystem, fb, *, forcing=None,
                       check_law: bool = False, linear=None,
                       mode=None) -> None:
    """The refusals of a VelocityMode (card D-P4.2, D-P4.5), in this order: a
    per-cell system, a stagnant system, a feedback model (the system's own
    or the call's), a law other than a Sinusoid (check_law; a
    :class:`FlowStep` is taken by the nonlinear circuit-wide run only),
    linear=False on any mode but the circuit-wide flow-rate change (card
    P4b; ``mode`` given)."""
    if td.cells is not None:
        raise ValueError('a VelocityMode needs a flowing system built by '
                         'from_noise_system: a per-cell system (from_static_state) '
                         'is refused (card TASK-20261025-03 D-P4.2)')
    if td.noise_system.kind != 'flowing':
        raise ValueError('a VelocityMode needs a flowing system (u > 0): a stagnant '
                         'system has no fuel speed to perturb (card D-P4.2)')
    if fb is not None:
        raise ValueError('a VelocityMode is refused on a system with feedback (card '
                         'TASK-20261025-03 D-P4.2): build the system without a '
                         'feedback model and pass feedback=None')
    flow = _is_flow_run(mode, linear)
    if check_law:
        if isinstance(forcing, FlowStep):
            if not flow:
                raise ValueError('a FlowStep (u = u0 (1 + a) held from t = 0) is '
                                 'the law of the nonlinear circuit-wide flow-rate '
                                 "change only (VelocityMode(0.0, loop_transit="
                                 "'modulated') with linear=False; card "
                                 'TASK-20261025-03 P4b, V-C1): refused here')
        elif not isinstance(forcing, Sinusoid):
            raise ValueError('a VelocityMode takes a Sinusoid only: a general law '
                             f'a(t) is refused (card D-P4.2), got {forcing!r}')
    if isinstance(linear, (bool, np.bool_)) and not linear and not flow:
        raise ValueError(_velocity_nonlinear_message())


def _velocity_nonlinear_message() -> str:
    return ('this VelocityMode is a linear source mode only: linear=False is '
            'refused (card TASK-20261025-03 D-P4.2, OQ-20). A fluid-carried '
            'du(x, t) has no consistent nonlinear 1-D state (the continuity '
            'equation makes it resonant; docs/BENCHMARKS.md, "Velocity forcing '
            'options", caveat D3); only the circuit-wide flow-rate change '
            "(k = 0.0, loop_transit='modulated') is stepped nonlinearly (card "
            'P4b, the fluid clock): pass linear=True')


def _steady_precursors(td: TimeDomainSystem) -> np.ndarray:
    """C0 (C, n): the base system's steady precursors, the block's own solve
    of its precursor rows given phi0 with the loop at omega = 0 (the
    operator the solver steps, A0 + L(0))."""
    G, n, C = td.G, td.n, td.C
    nG = n*G
    phi0 = np.asarray(td.phi0, dtype=float).ravel()
    if C == 0:
        return np.zeros((0, n))
    full = (td.A0 + _real_of(td.loop_matrix(0.0), 'L(0)')).tocsc()
    A_CC = full[nG:, nG:].tocsc()
    A_Cp = full[nG:, :nG].tocsc()
    C0 = -splu(A_CC).solve(np.asarray(A_Cp@phi0, dtype=float))
    return np.asarray(C0, dtype=float).reshape(C, n)


def velocity_source(td: TimeDomainSystem, mode: VelocityMode,
                    omega: float) -> dict:
    """The forcing per unit amplitude (du = 1 cm/s) of a :class:`VelocityMode`
    at omega on a flowing :func:`from_noise_system` system (card
    TASK-20261025-03 P4a, D-P4.1).

    Calls ``perturbations.velocity_forcing_fv(td.mesh, td.phi0, C0, 1.0,
    precursors, u, nu_sigma_f, k=k, omega=omega, loop_time_s=,
    return_fraction=, velocity_form=, loop_transit=)`` on the base system
    (the rebuilt one for ``fv_critical``): ``nu_sigma_f`` its (G,) group
    values as a (G, n) array, ``C0`` the block's own steady precursors
    (``-splu(A_CC) (A_Cp phi0)`` on the precursor rows of ``A0 + L(0)``),
    ``k = omega/u`` for ``'advected'``. ``B`` (n_state,) complex in the block
    layout: ``B[:nG] = b_n``, ``B[nG:] = b_C``, then ``B[(G + i) n] += u/dx_0
    * q_in,i`` (row 0 of family i, as ``flowing.solve_coupled``'s
    ``source_inlet``).

    Returns dict ``b_n`` (G, n), ``b_C`` (C, n), ``source_inlet`` (C,), ``B``,
    ``C0`` (C, n), ``k`` (rad/cm), ``omega``, ``u``, ``record``. ValueError:
    the refusals of D-P4.2 that apply (per-cell, stagnant, feedback) and
    every refusal of ``velocity_forcing_fv``."""
    if not isinstance(td, TimeDomainSystem):
        raise ValueError('td must be a TimeDomainSystem')
    if not isinstance(mode, VelocityMode):
        raise ValueError('mode must be a VelocityMode')
    w = _positive_omega(omega, 'velocity_source')
    _velocity_refusals(td, td.feedback)
    ns = td.noise_system
    G, n = td.G, td.n
    nG = n*G
    u = float(ns.u)
    k = mode.wavenumber(w, u)
    C0 = _steady_precursors(td)
    nu = np.repeat(np.asarray(ns.group_values('nu_sigma_f'), dtype=float)[:, None],
                   n, axis=1)
    b_n, b_C, q_in = _perturbations.velocity_forcing_fv(
        td.mesh, td.phi0, C0, 1.0, list(ns.precursors), u, nu, k=k, omega=w,
        loop_time_s=ns.loop_time_s, return_fraction=ns.return_fraction,
        velocity_form=mode.velocity_form, loop_transit=mode.loop_transit)
    b_n = np.asarray(b_n, dtype=complex)
    b_C = np.asarray(b_C, dtype=complex).reshape(td.C, n)
    q_in = np.asarray(q_in, dtype=complex)
    B = np.zeros(td.n_state, dtype=complex)
    B[:nG] = b_n.ravel()
    B[nG:] = b_C.ravel()
    dx0 = td.mesh.cell_widths[0]
    for i, q in enumerate(q_in):
        B[(G + i)*n] += u/dx0*q
    record = dict(mode=mode.describe(), omega_rad_s=w, k_rad_cm=k,
                  k_rule=('advected: k = omega/u (true omega)' if mode.advected
                          else 'given'),
                  u_cm_s=u, delta_u_per_unit_amplitude=1.0,
                  source_inlet=[[float(q.real), float(q.imag)] for q in q_in],
                  b_C_abs_max=(float(np.abs(b_C).max()) if b_C.size else 0.0),
                  B_abs_max=(float(np.abs(B).max()) if B.size else 0.0),
                  C0_rule=_C0_RULE, B_rule=_B_RULE, base=td.base, k_fv=td.k_fv)
    return dict(b_n=b_n, b_C=b_C, source_inlet=q_in, B=B, C0=C0, k=k, omega=w,
                u=u, record=record)


def _velocity_plan(td: TimeDomainSystem, mode: VelocityMode, forcing):
    """The plan of a VelocityMode (card D-P4.1): no cross-section term, the
    forcing vector B of :func:`velocity_source` at the Sinusoid's omega."""
    _velocity_refusals(td, td.feedback, forcing=forcing, check_law=True)
    omega = float(forcing.omega)
    vel = velocity_source(td, mode, omega)
    return _ModePlan(forcing, None, omega, float(forcing.amplitude), forcing.start,
                     (), velocity=vel['B'], velocity_record=vel['record'])


def _velocity_signal(plan, t: float) -> np.ndarray:
    """The forcing of a velocity plan at t (n_state,) real: ``A Re(phase_s B
    exp(+i omega t)) = A (B.real cph - B.imag sph)`` (card D-P4.1)."""
    cph, sph = _phase_scalars(plan.omega, t, plan.start)
    B = plan.velocity
    return plan.amplitude*(B.real*cph - B.imag*sph)


# ---------------------------------------------------------------------------
# TASK-20261027-03 P3, D8: the augmented (neutron + thermal) system
# ---------------------------------------------------------------------------

def _real_of(a, what: str) -> sp.csc_matrix:
    """A sparse matrix whose imaginary part is exactly zero, as a real csc
    matrix (no zero elimination: the pattern stays)."""
    a = sp.csc_matrix(a)
    data = np.asarray(a.data)
    if np.iscomplexobj(data):
        if np.any(data.imag != 0):
            raise ValueError(f'{what}: the imaginary part is not exactly zero')
        data = data.real
    return sp.csc_matrix((np.array(data, dtype=float), a.indices.copy(),
                          a.indptr.copy()), shape=a.shape)


@dataclasses.dataclass(frozen=True, eq=False)
class AugmentedSystem:
    """The augmented semi-discrete system of a :class:`TimeDomainSystem` and
    a ``feedback.FeedbackModel`` (card TASK-20261027-03 P3, D8).

    Unknowns ``z = (dx, theta)`` (length ``n_state + 2 n_nodes``), theta the
    salt then graphite node temperature deviations in K. ``A`` the real
    block at omega = 0 without loop entries, ``[[A0, B_T], [coupling,
    T0]]`` (``coupling`` = -P in feedback's rate form, ``T0`` the thermal
    rows at omega = 0 without the loop entry, feedback's direct power term
    included); ``M`` = diag(M of the neutron and precursor rows, 1 on the
    thermal rows: the rate form divides each thermal row by its node heat
    capacity). ``thermal_loop``: (row, column, coefficient) of the thermal
    inlet entry ``-Wc/(w_0 M_f) r_T`` (real, the time-domain coefficient;
    the exp(-i omega tau_L) phase enters only through
    :meth:`loop_matrix`), None without a loop. ``x0_inf`` the largest
    |entry| of the steady state x0 = (phi0, C0) (C0 from the precursor rows
    of A0 + L(0)); ``dT_core`` = P0/Wc (stagnant P0/K_s), ``theta_scale``
    the temperature scale of the convergence test (dT_core, or 1 K when P0
    = 0); ``T_th`` = max(M_g/hA, M_f/(Wc + hA)) (stagnant Wc -> K_s), None
    when hA = 0; ``is_zero`` the zero short-circuit's condition."""
    feedback: object
    setup: dict = dataclasses.field(repr=False)
    noise_system: NoiseSystem = dataclasses.field(repr=False)
    precursor_loop: LoopData | None = dataclasses.field(repr=False)
    n_state: int
    n_nodes: int
    A: sp.csc_matrix = dataclasses.field(repr=False)
    M: sp.csc_matrix = dataclasses.field(repr=False)
    B_T: sp.csc_matrix = dataclasses.field(repr=False)
    coupling: sp.csc_matrix = dataclasses.field(repr=False)
    T0: sp.csc_matrix = dataclasses.field(repr=False)
    thermal_loop: tuple | None
    x0_inf: float
    dT_core: float
    theta_scale: float
    T_th: float | None
    is_zero: bool

    @property
    def n_total(self) -> int:
        return self.n_state + 2*self.n_nodes

    def loop_matrix(self, omega: float) -> sp.csc_matrix:
        """L_a(omega): the precursor loop entries (as
        :meth:`TimeDomainSystem.loop_matrix`) and the thermal inlet entry
        ``-Wc/(w_0 M_f) r_T exp(-i omega tau_L)`` (feedback's own value), in
        the augmented layout; zero without a loop."""
        N, NZ = self.n_state, self.n_total
        Ln = _loop_matrix(self.precursor_loop, self.noise_system, omega).tocoo()
        rows = [Ln.row.astype(np.int64)]
        cols = [Ln.col.astype(np.int64)]
        vals = [np.asarray(Ln.data, dtype=complex)]
        if self.thermal_loop is not None:
            r, c, _ = self.thermal_loop
            rows.append(np.array([r], dtype=np.int64))
            cols.append(np.array([c], dtype=np.int64))
            vals.append(np.array([_fbm._thermal_loop_value(self.setup, omega)],
                                 dtype=complex))
        return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                     np.concatenate(cols))),
                             shape=(NZ, NZ), dtype=complex)

    def describe(self) -> dict:
        st = self.setup
        return dict(model=self.feedback.describe(), derived=_fbm._derived(st),
                    n_state=self.n_state, n_nodes=self.n_nodes,
                    layout=('z = (phi_1..phi_G, C_1..C_C per cell, T_0..T_{n_T-1}, '
                            'Gamma_0..Gamma_{n_T-1}); temperatures in K'),
                    mass=('diag(M, 1): the thermal rows in rate form (each divided '
                          'by its node heat capacity)'),
                    thermal_loop=(None if self.thermal_loop is None else
                                  dict(row=int(self.thermal_loop[0]),
                                       column=int(self.thermal_loop[1]),
                                       coefficient_per_s=float(self.thermal_loop[2]),
                                       tau_L_s=st['tau_L'], r_T=st['r_T'])),
                    x0_inf=self.x0_inf, dT_core_K=self.dT_core,
                    theta_scale_K=self.theta_scale, T_th_s=self.T_th,
                    zero_short_circuit=self.is_zero)


def _build_augmented(td: TimeDomainSystem, fb) -> AugmentedSystem:
    """The D8 augmented system of td and fb (feedback._setup on the base
    system td.noise_system: every feedback refusal is a ValueError)."""
    ns = td.noise_system
    if fb.thermal.plant is not None:
        raise ValueError('msrnoise.time_domain refuses a feedback model with a plant '
                         '(PlantReturn): the frequency-dependent loop return is frequency '
                         'domain only (card TASK-20261027-03 P6b, D12)')
    if fb.thermal.separate_heat_transport:
        raise ValueError('msrnoise.time_domain refuses a feedback model with a separate heat '
                         'transport (ThermalModel heat_speed_cm_s, heat_loop_time_s): the '
                         'thermal loop entry shares the precursor loop and its ring index '
                         '(card TASK-20261027-03 P7, D13)')
    st = _fbm._setup(ns, fb)
    N, nT = td.n_state, int(st['n_nodes'])
    if st['N'] != N:
        raise ValueError('internal: the feedback state size differs from the '
                         'time-domain system')
    T0 = _real_of(_fbm._thermal_matrix(st, 0.0, include_loop=False), 'T(0)')
    B_T = _real_of(st['B_T'], 'B_T')
    coupling = _real_of(st['coupling'], 'the power coupling')
    A = sp.bmat([[td.A0, B_T], [coupling, T0]], format='csc')
    A = _real_of(A, 'A_a')
    M = sp.diags(np.concatenate([td.M.diagonal(), np.ones(2*nT)]), 0,
                 format='csc')
    th = fb.thermal
    thermal_loop = None
    if st['loop']:
        coeff = _fbm._thermal_loop_value(st, 0.0)
        if coeff.imag != 0:
            raise ValueError('internal: the thermal loop entry at omega = 0 is '
                             'not real')
        thermal_loop = (N, N + nT - 1, float(coeff.real))
    # x0 = (phi0, C0): C0 from the precursor rows of the steady block with
    # its loop at omega = 0 (the scale of the chord convergence test)
    G, n, C = td.G, td.n, td.C
    nG = n*G
    phi0 = np.asarray(td.phi0, dtype=float).ravel()
    x0_inf = float(np.abs(phi0).max())
    if C > 0:
        full = (td.A0 + _real_of(td.loop_matrix(0.0), 'L(0)')).tocsc()
        A_CC = full[nG:, nG:].tocsc()
        A_Cp = full[nG:, :nG].tocsc()
        C0 = -splu(A_CC).solve(np.asarray(A_Cp@phi0, dtype=float))
        x0_inf = max(x0_inf, float(np.abs(C0).max()))
    P0 = float(th.power_W)
    Mf = float(th.salt_heat_capacity_J_per_K)
    Mg = float(th.graphite_heat_capacity_J_per_K)
    hA = float(th.conductance_W_per_K)
    if st['flowing']:
        sink = float(st['Wc'])
    else:
        sink = float(th.sink_conductance_W_per_K)
    dT_core = P0/sink
    theta_scale = dT_core if dT_core > 0 else 1.0
    T_th = None if hA == 0 else max(Mg/hA, Mf/(sink + hA))
    return AugmentedSystem(fb, st, ns, td.loop, N, nT, A, M, B_T, coupling, T0,
                           thermal_loop, x0_inf, dT_core, theta_scale, T_th,
                           bool(fb.is_zero))


def _refuse_frequency_domain_feedback(feedback) -> None:
    """Refuse a feedback model that is frequency domain only: salt
    expansion (density_void.SaltExpansion; card TASK-20261211-02 DV1,
    OQ-6), void feedback (density_void.VoidChannels; DV3, OQ-6), a
    density_void.ChannelSet (DV2, OQ-6), and decay heat (card
    TASK-20261111-01 P4: the time-domain solver has no emitter state; the
    plug-flow cell transfer of salt-carried families has no finite-state
    time form)."""
    if feedback is not None and isinstance(getattr(feedback, 'channels', None),
                                           _dv.VoidChannels):
        raise ValueError('msrnoise.time_domain refuses a feedback model with void feedback '
                         '(density_void.VoidChannels): frequency domain only (card '
                         'TASK-20261211-02 DV3, OQ-6)')
    if feedback is not None and isinstance(getattr(feedback, 'channels', None),
                                           _dv.SaltExpansion):
        raise ValueError('msrnoise.time_domain refuses a feedback model with salt expansion '
                         '(density_void.SaltExpansion): frequency domain only (card '
                         'TASK-20261211-02 DV1, OQ-6)')
    if feedback is not None and isinstance(getattr(feedback, 'channels', None),
                                           _dv.ChannelSet):
        raise ValueError('msrnoise.time_domain refuses a feedback model with a '
                         'density_void.ChannelSet: frequency domain only (card '
                         'TASK-20261211-02 DV2, OQ-6)')
    if feedback is not None and getattr(feedback, 'decay_heat', None) is not None:
        raise ValueError('msrnoise.time_domain refuses a feedback model with decay heat '
                         '(FeedbackModel.decay_heat): the time-domain solver has no '
                         'emitter state; decay heat is frequency domain only '
                         '(feedback.kernel, at_power; card TASK-20261111-01 P4)')


def _resolve_feedback(td: TimeDomainSystem, feedback):
    """The feedback model of a call: the keyword's, else the system's own
    (None: the landed solver). A model at call time on a system built with
    another one raises."""
    if feedback is None:
        return td.feedback
    if td.cells is not None:
        raise ValueError('a per-cell system built by from_static_state takes no '
                         'feedback model (card TASK-20261025-03 D-P3.1): pass '
                         'feedback=None')
    if not isinstance(feedback, _fbm.FeedbackModel):
        raise ValueError('feedback must be a msrnoise.feedback.FeedbackModel '
                         f'or None, got {feedback!r}')
    _refuse_frequency_domain_feedback(feedback)
    if td.feedback is not None and feedback is not td.feedback:
        raise ValueError('this TimeDomainSystem was built with another feedback '
                         'model: pass feedback=None to use its own, or build '
                         'the system without one')
    return feedback


def _augmented_of(td: TimeDomainSystem, fb) -> AugmentedSystem:
    if td.augmented is not None and td.feedback is fb:
        return td.augmented
    return _build_augmented(td, fb)


def augmented_system(td: TimeDomainSystem, feedback: object = None) \
        -> AugmentedSystem:
    """The :class:`AugmentedSystem` of td with ``feedback`` (or td's own
    model; card TASK-20261027-03 P3, D8). ValueError without a model."""
    if not isinstance(td, TimeDomainSystem):
        raise ValueError('td must be a TimeDomainSystem')
    fb = _resolve_feedback(td, feedback)
    if fb is None:
        raise ValueError('augmented_system needs a feedback model: pass '
                         'feedback=... or build the system with '
                         'from_noise_system(..., feedback=...)')
    return _augmented_of(td, fb)


# ---------------------------------------------------------------------------
# D5: the per-cell amplitude plan of one mode and one law
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Sinusoid:
    """The amplitude law of record (card D5): the per-cell perturbation of
    every term of the mode is ``A Re(phase_s s_i exp(+i omega t))`` with
    ``phase_s = 1`` for ``start='cos'`` (of record) and ``-i`` for
    ``start='sin'``. ``omega > 0`` rad/s. ``amplitude`` finite (0 allowed:
    the unperturbed run)."""
    omega: float
    amplitude: float
    start: str = 'cos'

    def __post_init__(self):
        if self.start not in ('cos', 'sin'):
            raise ValueError(f"sinusoid start must be 'cos' or 'sin', got {self.start!r}")
        omega = float(self.omega)
        if not (math.isfinite(omega) and omega > 0):
            raise ValueError(f'sinusoid omega must be finite and > 0 '
                             f'(omega <= 0 or not finite refused), got {omega!r}')
        if not math.isfinite(float(self.amplitude)):
            raise ValueError('sinusoid amplitude must be finite, '
                             f'got {self.amplitude!r}')

    def describe(self) -> dict:
        return dict(kind='sinusoid', omega_rad_s=float(self.omega),
                    amplitude=float(self.amplitude), start=self.start)


@dataclasses.dataclass(frozen=True)
class FlowStep:
    """The constant flow-rate shift of card TASK-20261025-03 P4b (V-C1):
    ``u(t) = u0 + amplitude`` for t >= 0 (``p(t) = 1`` held from t = 0;
    ``u0`` before), ``amplitude`` = du in cm/s, finite (0 allowed: the
    unperturbed run). Taken only by the nonlinear run of the circuit-wide
    flow-rate change (``VelocityMode(0.0, loop_transit='modulated')``,
    ``linear=False``) on a delayed loop with ``m=`` (no period, so no N);
    refused (ValueError) everywhere else."""
    amplitude: float

    def __post_init__(self):
        if isinstance(self.amplitude, (bool, np.bool_)) \
                or not isinstance(self.amplitude, numbers.Real) \
                or not math.isfinite(float(self.amplitude)):
            raise ValueError('FlowStep amplitude must be a finite real number '
                             f'(du in cm/s), got {self.amplitude!r}')

    def describe(self) -> dict:
        return dict(kind='flow_step', amplitude=float(self.amplitude),
                    law='p(t) = 1 for t >= 0 (u0 before)')


@dataclasses.dataclass(frozen=True)
class _TermSignal:
    """One mode term's per-cell amplitude pieces (card D5) (internal).

    ``unit``: the (G,) per-group per-unit-amplitude value
    ``coefficient*w_g*scale_g``. For the sinusoid path ``c`` is the (G, n)
    per-cell complex amplitude ``unit[:, None]*s[None, :]`` with s the
    shape's cell values at omega (real for real shapes, ``exp(-i omega
    x/u)`` for advected ones). For the law path the per-cell values are
    re-evaluated per term with ``a(t)``: ``shape`` the (n,) real per-cell
    shape of a real shape, or ``delay`` the (n,) x/u time offsets of
    advected cells (one of the two, never both). A :class:`CellMode`'s law
    path carries ``cells``, its (G, n) real values, instead (card
    TASK-20261025-03 D-P3.2): the per-cell values are ``a(t) * cells``."""
    kind: str
    unit: np.ndarray
    c: np.ndarray | None = None
    shape: np.ndarray | None = None
    delay: np.ndarray | None = None
    cells: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class _ModePlan:
    """One mode's plan with one amplitude law (internal)."""
    sinusoid: Sinusoid | None
    law: object | None
    omega: float | None
    amplitude: float
    start: str
    terms: tuple
    b_n: np.ndarray | None = None
    b_C: np.ndarray | None = None
    inlet: bool = False           # an inlet-temperature mode (TASK-20261027-03 P3)
    # TASK-20261025-03 P4a: a VelocityMode's forcing vector B (n_state,)
    # complex per unit amplitude, and its record; None for every other mode
    velocity: np.ndarray | None = None
    velocity_record: dict | None = None

    @property
    def has_dA(self) -> bool:
        return any(per.kind in ('absorption', 'fission') for per in self.terms)


def _term_scale(term, ns: NoiseSystem, key: str) -> np.ndarray:
    """The per-group ``scale`` of a cross-section term (per the
    ``Term.forcing`` convention: relative amplitudes scale by the base
    system's critical value, 1/cm amplitudes are absolute)."""
    RELATIVE = noise_sim.RELATIVE
    G = ns.G
    if term.unit == RELATIVE:
        scale = ns.group_values(key)
        w = noise_sim._weights(term.groups, G, f'{term.kind} term')
        zero = [int(g) for g in np.flatnonzero(w) if scale[g] == 0]
        if zero:
            raise ValueError(f'relative {term.kind} amplitude of group(s) '
                             f'{zero}: {key} is 0 there (use 1/cm)')
        return scale
    return np.ones(G)


def _term_weights(term, G: int) -> np.ndarray:
    return noise_sim._weights(term.groups, G, f'{term.kind} term')


def _refuse_attributed(mode) -> None:
    """Card TASK-20261211-02 DV2 (OQ-6): an attributed mode
    (density_void.AttributedMode) is frequency domain only; DV3: so is a
    pressure mode (density_void.PressureMode)."""
    if isinstance(mode, _dv.PressureMode):
        raise ValueError('msrnoise.time_domain refuses a pressure mode '
                         f'(density_void.PressureMode {mode.name!r}): frequency domain only '
                         '(card TASK-20261211-02 DV3, OQ-6)')
    if isinstance(mode, _dv.AttributedMode):
        raise ValueError('msrnoise.time_domain refuses an attributed mode '
                         f'(density_void.AttributedMode {mode.name!r}): frequency domain only '
                         '(card TASK-20261211-02 DV2, OQ-6); pass the wrapped noise_sim.Mode')


def _plan(td: TimeDomainSystem, mode: Mode, forcing) -> tuple:
    """Build the per-cell amplitude plan of one mode with one amplitude law
    (card D5, the R-1 refusals), returning ``(_ModePlan, ns)``. A per-cell
    system takes a :class:`CellMode` (``ns`` is then None; card
    TASK-20261025-03 D-P3.2). A :class:`VelocityMode` (card P4a) gives the
    plan of :func:`_velocity_plan` (its refusals first). An attributed mode
    (card TASK-20261211-02 DV2) is refused."""
    _refuse_attributed(mode)
    if isinstance(mode, VelocityMode):
        return _velocity_plan(td, mode, forcing), td.noise_system
    if td.cells is not None or isinstance(mode, CellMode):
        return _cell_plan(td, mode, forcing), None
    if not isinstance(mode, Mode):
        raise ValueError('mode must be a msrnoise.noise_sim.Mode')
    ns = td.noise_system
    G, n = td.G, td.n
    sinusoid = forcing if isinstance(forcing, Sinusoid) else None
    law = forcing if sinusoid is None else None
    if sinusoid is None and not callable(forcing):
        raise ValueError('forcing must be a Sinusoid or a callable of time '
                         f'(a general law a(t)), got {forcing!r}')
    omega = float(sinusoid.omega) if sinusoid is not None else None
    terms = []
    for term in mode.terms:
        w = _term_weights(term, G)
        if term.kind == 'absorption':
            scale = _term_scale(term, ns, 'sigma_a')
        elif term.kind == 'fission':
            scale = _term_scale(term, ns, 'nu_sigma_f')
        else:
            scale = np.ones(G)
        unit = term.coefficient*w*scale
        if sinusoid is not None:
            s = np.asarray(term.shape.cell_values(ns, omega), dtype=complex)
            terms.append(_TermSignal(term.kind, unit, c=unit[:, None]*s[None, :]))
        else:
            if term.shape.kind == 'advected':
                if ns.kind != 'flowing':
                    raise ValueError('an advected shape needs a flowing '
                                     'system (u > 0); it is refused on a '
                                     'stagnant system (card R-1)')
                delay = ns.mesh.cell_centers/float(ns.u)
                terms.append(_TermSignal(term.kind, unit, delay=delay))
            else:
                s = np.asarray(term.shape.cell_values(ns, 0.0))
                if np.iscomplexobj(s):
                    raise ValueError('a complex explicit shape takes '
                                     'sinusoids only: a general law a(t) is '
                                     f'refused on the shape of {term.kind!r}')
                terms.append(_TermSignal(term.kind, unit, shape=s.astype(float)))
    b_n, b_C = (None, None)
    if sinusoid is not None:
        b_n, b_C = mode.forcing(ns, omega)
    return _ModePlan(sinusoid, law, omega, (float(sinusoid.amplitude)
                                            if sinusoid else 1.0),
                     (sinusoid.start if sinusoid else 'cos'),
                     tuple(terms), b_n, b_C), ns


def _cell_plan(td: TimeDomainSystem, mode, forcing) -> _ModePlan:
    """The plan of a :class:`CellMode` on a per-cell system (card
    TASK-20261025-03 D-P3.2): one term, ``unit`` = ones (G,), the per-cell
    values ``A Re(phase_s values exp(+i omega t))`` for a Sinusoid and
    ``a(t) values`` for a law. Refusals (ValueError): a CellMode on a
    from_noise_system system, any other mode on a per-cell system, values
    of another shape than (G, n), a fission mode where the critical
    nu_sigma_f is 0 in every cell it touches."""
    if td.cells is None:
        raise ValueError(f'mode {getattr(mode, "name", None)!r} is a CellMode, which '
                         'only a per-cell system built by from_static_state takes; '
                         'this system was built by from_noise_system (use '
                         'noise_sim.Mode)')
    if not isinstance(mode, CellMode):
        raise ValueError('a per-cell system built by from_static_state takes '
                         'CellMode modes only: a noise_sim.Mode (or any other mode) '
                         f'needs from_noise_system, got {type(mode).__name__}')
    vals = mode.values
    _require_cell_shape(td, vals, f'CellMode {mode.name!r} values')
    if mode.kind == 'fission':
        touched = np.flatnonzero(np.any(vals != 0.0, axis=0))
        if not np.any(td.cells.nu_sigma_f_critical[:, touched] > 0):
            raise ValueError(f'fission CellMode {mode.name!r}: nu_sigma_f is 0 in every '
                             'group of every cell it touches (no fission to perturb '
                             f'there; {touched.size} cell(s) touched)')
    sinusoid = forcing if isinstance(forcing, Sinusoid) else None
    if sinusoid is None and not callable(forcing):
        raise ValueError('forcing must be a Sinusoid or a callable of time '
                         f'(a general law a(t)), got {forcing!r}')
    unit = np.ones(td.G)
    if sinusoid is not None:
        term = _TermSignal(mode.kind, unit, c=np.asarray(vals, dtype=complex))
        omega = float(sinusoid.omega)
        return _ModePlan(sinusoid, None, omega, float(sinusoid.amplitude),
                         sinusoid.start, (term,))
    term = _TermSignal(mode.kind, unit, cells=np.asarray(vals, dtype=float))
    return _ModePlan(None, forcing, None, 1.0, 'cos', (term,))


def _cell_forcing_vector(td: TimeDomainSystem, mode) -> np.ndarray:
    """B (n_state,) complex of a CellMode per unit amplitude (card D9 on a
    per-cell system): ``-dA(values) x0 + q(values)``, the deviation forcing
    at the unit per-cell values (real values: B is real)."""
    plan = _cell_plan(td, mode, Sinusoid(1.0, 1.0, 'cos'))
    vals = np.asarray(plan.terms[0].c.real, dtype=float)
    zero = np.zeros((td.G, td.n))
    dsa = vals if mode.kind == 'absorption' else zero
    dnu = vals if mode.kind == 'fission' else zero
    q = vals if mode.kind == 'source' else zero
    return np.asarray(_deviation_forcing(td, dsa, dnu, q), dtype=complex)


# ---------------------------------------------------------------------------
# per-step forcing evaluation (card D4, D5)
# ---------------------------------------------------------------------------

def _phase_scalars(omega: float, t: float, start: str):
    """(cph, sph) = the real and imaginary parts of phase_s*exp(+i omega t)
    (card D5); ``phase_s = 1`` for a cosine start and ``-i`` for a sine."""
    c = math.cos(omega*t)
    s = math.sin(omega*t)
    if start == 'cos':
        return c, s                      # phase_s = 1
    return s, -c                         # phase_s = -i


def _plan_signals(plan: _ModePlan, t: float, G: int, n: int):
    """(dsa, dnu, q), each (G, n) real: the per-cell multiplicative deltas
    and the external source of the mode at t (card D5)."""
    dsa = dnu = q = None
    if plan.sinusoid is not None:
        cph, sph = _phase_scalars(plan.omega, t, plan.start)
        for per in plan.terms:
            v = plan.amplitude*(per.c.real*cph - per.c.imag*sph)
            if per.kind == 'absorption':
                dsa = v.copy() if dsa is None else dsa + v
            elif per.kind == 'fission':
                dnu = v.copy() if dnu is None else dnu + v
            else:
                q = v.copy() if q is None else q + v
    else:
        a_t = float(plan.law(t))
        if not math.isfinite(a_t):
            raise ValueError(f'a(t) must return a finite value at t={t!r}')
        for per in plan.terms:
            if per.cells is not None:
                v = a_t*per.cells                  # a CellMode (D-P3.2)
            elif per.delay is not None:
                p = np.asarray(plan.law(np.asarray(t) - per.delay), dtype=float)
                if p.shape != per.delay.shape:
                    raise ValueError('a(t) must be vectorized: one value per '
                                     'sample time array, got shape '
                                     f'{p.shape!r} for {len(per.delay)} cells')
                if not np.all(np.isfinite(p)):
                    raise ValueError('a(t) returned a non-finite value')
                v = per.unit[:, None]*p[None, :]
            else:
                v = a_t*(per.unit[:, None]*per.shape[None, :])
            if per.kind == 'absorption':
                dsa = v.copy() if dsa is None else dsa + v
            elif per.kind == 'fission':
                dnu = v.copy() if dnu is None else dnu + v
            else:
                q = v.copy() if q is None else q + v
    z = np.zeros((G, n))
    return dsa if dsa is not None else z, dnu if dnu is not None else z, \
        q if q is not None else z


def _lu_solve(lu, rhs) -> np.ndarray:
    """A solve with real SuperLU factors of a possibly complex RHS: a
    complex vector is split when its imaginary part is not exactly 0."""
    rhs = np.asarray(rhs)
    if rhs.dtype.kind != 'c':
        return lu.solve(rhs)
    if np.all(rhs.imag == 0):
        return lu.solve(np.ascontiguousarray(rhs.real))
    return lu.solve(np.ascontiguousarray(rhs.real)) \
        + lu.solve(np.ascontiguousarray(rhs.imag))*1j


def _real_if_exact(v):
    """A value to store into a real array: its real part when it is complex
    with every imaginary part exactly 0 (a tau = 0 loop's complex step
    matrix), else v unchanged. The stored value equals numpy's cast bit for
    bit; only the spurious ComplexWarning goes (REV-1504bc4-02)."""
    v = np.asarray(v)
    if v.dtype.kind == 'c' and not np.any(v.imag):
        return v.real
    return v


def _deviation_forcing(td: TimeDomainSystem, dsa: np.ndarray,
                       dnu: np.ndarray, q: np.ndarray) -> np.ndarray:
    """f (n*(G+C),) complex: ``-dA(t) x0 + q(t)`` from the per-cell deltas
    (card D4: absorption and fission act on the flux, so only phi0 is
    needed). The forcing b_n/b_C of a linearized mode per unit amplitude is
    exactly this at the sinusoid's per-unit values."""
    n, G, C = td.n, td.G, td.C
    dsa = np.asarray(dsa, dtype=float)*td.phi0
    dnu = np.asarray(dnu, dtype=float)
    f_n = -dsa
    for h in range(G):
        f_n = f_n + td.chi_p*((1.0 - float(td.betas[:, h].sum()))
                              *dnu[h]*td.phi0[h])
    out = np.zeros(n*(G + C), dtype=float)
    out[:n*G] = f_n.ravel()
    out[n*G:] = (td.betas @ (dnu*td.phi0)).ravel()
    out[:n*G] += np.asarray(q, dtype=float).ravel()
    return out


# ---------------------------------------------------------------------------
# TASK-20261027-03 P3: the inlet-temperature mode and the thermal forcing
# ---------------------------------------------------------------------------

def _is_inlet(mode) -> bool:
    return isinstance(mode, _fbm.InletTemperatureMode)


def _plan_any(td: TimeDomainSystem, mode, forcing) -> _ModePlan:
    """The plan of a noise_sim.Mode (as :func:`_plan`) or of an
    inlet-temperature mode (no cross-section or source term: its forcing
    is the thermal inlet row's only; flowing systems only)."""
    if not _is_inlet(mode):
        return _plan(td, mode, forcing)[0]
    if td.noise_system.kind != 'flowing':
        raise ValueError('an inlet-temperature mode needs a flowing system: a '
                         'stagnant system has no inlet (card R-1)')
    sinusoid = forcing if isinstance(forcing, Sinusoid) else None
    if sinusoid is None and not callable(forcing):
        raise ValueError('forcing must be a Sinusoid or a callable of time '
                         f'(a general law a(t)), got {forcing!r}')
    return _ModePlan(sinusoid, None if sinusoid is not None else forcing,
                     float(sinusoid.omega) if sinusoid is not None else None,
                     float(sinusoid.amplitude) if sinusoid is not None else 1.0,
                     sinusoid.start if sinusoid is not None else 'cos', (),
                     inlet=True)


def _inlet_value(plan: _ModePlan, t: float) -> float:
    """The inlet temperature deviation dT_in(t) in K of an inlet plan:
    ``A Re(phase_s exp(+i omega t))`` for a Sinusoid, ``a(t)`` for a law."""
    if plan.sinusoid is not None:
        cph, _ = _phase_scalars(plan.omega, t, plan.start)
        return plan.amplitude*cph
    a_t = float(plan.law(t))
    if not math.isfinite(a_t):
        raise ValueError(f'a(t) must return a finite value at t={t!r}')
    return a_t


def _thermal_forcing(aug: AugmentedSystem, plan: _ModePlan, t: float,
                     dnu: np.ndarray, phi0: np.ndarray) -> np.ndarray:
    """The thermal rows of f(t) (2 n_T,): the mode's direct power term
    ``rate_j (1/Pi0) sum_{i in N_j} sum_g dnu_m,g,i(t) phi0_g,i dx_i``
    (fission terms; rate_j = gamma P0/(w_j M_f) on the salt rows and
    (1 - gamma) P0/(w_j M_g) on the graphite rows), or the inlet forcing
    ``Wc/(w_0 M_f) dT_in(t)`` on the first salt row (inlet mode)."""
    st = aug.setup
    nT = aug.n_nodes
    out = np.zeros(2*nT)
    if plan.inlet:
        out[0] = st['rates']['flow'][0]*_inlet_value(plan, t)
        return out
    if not np.any(dnu != 0.0):
        return out
    dx = np.asarray(st['system'].mesh.cell_widths, dtype=float)
    cells = (np.asarray(dnu, dtype=float)*phi0).sum(axis=0)*dx/st['Pi0']
    dm = _fbm._node_sum(st['partition']['node_of_cell'], nT, cells)
    out[:nT] = st['rates']['power_salt']*dm
    out[nT:] = st['rates']['power_graphite']*dm
    return out


def forcing_at(td: TimeDomainSystem, mode, forcing, t: float, *,
               feedback: object = None) -> np.ndarray:
    """The right side f(t) of the deviation equation of one mode and one
    amplitude law at time t, as :func:`integrate` samples it (card U-1,
    TASK-20261027-03 U-FB and IT-1). Without a feedback model: ``-dA(t) x0
    + q(t)`` on the neutron and precursor rows (n_state,), the landed
    forcing bit for bit. With one (keyword, or the system's own): the
    augmented vector (n_state + 2 n_T,), whose thermal rows hold the mode's
    direct power term (fission terms) or the inlet forcing ``Wc/(w_0 M_f)
    dT_in(t)`` on the first salt row (inlet mode). A :class:`VelocityMode`
    (card TASK-20261025-03 P4a) gives ``A Re(phase_s B exp(+i omega t))``
    with B of :func:`velocity_source` (n_state,); its refusals apply (a
    feedback model, a general law, a per-cell or stagnant system)."""
    fb = _resolve_feedback(td, feedback)
    t = float(t)
    if isinstance(mode, VelocityMode):
        _velocity_refusals(td, fb, forcing=forcing, check_law=True)
    if fb is None:
        if _is_inlet(mode):
            raise ValueError('an inlet-temperature mode needs a feedback model: '
                             'pass feedback=... (keyword) or build the system '
                             'with from_noise_system(..., feedback=...)')
        plan, _ = _plan(td, mode, forcing)
        if plan.velocity is not None:
            return _velocity_signal(plan, t)
        return _deviation_forcing(td, *_plan_signals(plan, t, td.G, td.n))
    aug = _augmented_of(td, fb)
    plan = _plan_any(td, mode, forcing)
    dsa, dnu, q = _plan_signals(plan, t, td.G, td.n)
    return np.concatenate([_deviation_forcing(td, dsa, dnu, q),
                           _thermal_forcing(aug, plan, t, dnu, td.phi0)])


def sampled_law(x, fs) -> object:
    """A general amplitude law of a sampled record (card TASK-20261027-03 P3
    addendum): ``a(t) = x[k mod N]`` with ``k = round(t fs)`` (numpy.rint),
    the record taken as periodic; vectorized (a scalar time gives a scalar,
    an array an array). x: a finite real 1-D record of N >= 1 samples;
    fs > 0 Hz finite. A time off the sample grid, ``|t fs - k| > 1e-9``,
    raises ValueError naming it. Intended input: the one-channel record
    ``synthesis.synthesize_csd(...)['x'][0]`` of a K^2/Hz band."""
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f'sampled_law: the record must be 1-D, got shape '
                         f'{arr.shape!r}')
    if arr.size < 1:
        raise ValueError('sampled_law: the record is empty (N >= 1 samples)')
    if np.iscomplexobj(arr) or arr.dtype == bool or arr.dtype.kind not in 'iuf':
        raise ValueError('sampled_law: the record must be real (int or float), '
                         f'got dtype {arr.dtype}')
    rec = np.array(arr, dtype=float)
    if not np.all(np.isfinite(rec)):
        raise ValueError('sampled_law: the record must be finite')
    if isinstance(fs, (bool, np.bool_)):
        raise ValueError(f'sampled_law: fs must be finite and > 0 Hz, got {fs!r}')
    try:
        f = float(fs)
    except (TypeError, ValueError):
        raise ValueError(f'sampled_law: fs must be finite and > 0 Hz, '
                         f'got {fs!r}') from None
    if not (math.isfinite(f) and f > 0):
        raise ValueError(f'sampled_law: fs must be finite and > 0 Hz, got {fs!r}')
    rec.setflags(write=False)
    n_rec = rec.size

    def law(t):
        tt = np.asarray(t, dtype=float)
        u = tt*f
        k = np.rint(u)
        off = np.abs(u - k)
        if not np.all(np.isfinite(u)) or np.any(off > _SAMPLED_LAW_TOL):
            bad = tt.ravel()[int(np.argmax(np.where(np.isfinite(off), off,
                                                    np.inf).ravel()))]
            raise ValueError(f'sampled_law: t = {float(bad)!r} s is off the '
                             f'sample grid of fs = {f!r} Hz (|t fs - k| > '
                             f'{_SAMPLED_LAW_TOL:g})')
        idx = np.mod(k.astype(np.int64), n_rec)
        return rec[idx]

    law.record = dict(kind='sampled_law', fs_hz=f, n_samples=int(n_rec),
                      rule='a(t) = x[k mod N], k = rint(t fs), |t fs - k| <= 1e-9')
    return law


# ---------------------------------------------------------------------------
# D7: the step, settle and window rule of record
# ---------------------------------------------------------------------------

def _circuit_time(td: TimeDomainSystem) -> float:
    """T_c of the settle rule (card D7): tau + L/u (closed loop), L/u (open
    inlet, flowing), 0 (stagnant without families), and max with 1/lambda_min
    over the precursor families. A per-cell system (card TASK-20261025-03
    D-P3.3) takes its own L/u and loop by the same rule, except the
    stagnant limit (u == surrogate.STAGNANT_U exactly, open inlet): the
    stagnant rule, 1/lambda_min (0 without families)."""
    if td.cells is not None:
        cs = td.cells
        T_c = 0.0
        if not cs.stagnant_limit:
            T_c = td.mesh.length/float(cs.u)
            if td.loop is not None:
                T_c += float(td.loop.tau_s)
        if cs.precursors:
            T_c = max(T_c, 1.0/min(float(p['lambda']) for p in cs.precursors))
        return T_c
    ns = td.noise_system
    T_c = 0.0
    if ns.kind == 'flowing':
        T_c = ns.mesh.length/float(ns.u)
        if td.loop is not None:
            T_c += float(td.loop.tau_s)
    if ns.precursors:
        T_c = max(T_c, 1.0/min(float(p['lambda']) for p in ns.precursors))
    return T_c


def step_size(td: TimeDomainSystem, omega: float, N: int = 256) -> float:
    """The step size of record (card D7): ``dt_max = T/N`` with ``T =
    2 pi/omega``; on a closed loop with tau > 0 it is exact for the delay,
    ``dt = tau/m`` with ``m = ceil(tau/dt_max)``, so the loop history is
    sampled exactly. ``N >= 16``. Returns dt."""
    w = _positive_omega(omega, 'step_size')
    Nn = _check_N(N, 'N')
    T = 2.0*math.pi/w
    dt_max = T/float(Nn)
    if td.loop is not None and td.loop.delayed:
        m = int(math.ceil(td.loop.tau_s/dt_max))
        if m < 1:
            raise ValueError('delay steps m must be >= 1')
        return td.loop.tau_s/float(m)
    return dt_max


def settle_time(td: TimeDomainSystem, omega: float, *,
                feedback: object = None, _force_augmented: bool = False) -> float:
    """The settle time of record (card D7): ``t_s = max(10 T, 20 T_c)`` with
    ``T = 2 pi/omega`` and ``T_c = tau + L/u`` on a closed loop, ``L/u`` at
    an open inlet (flowing), ``1/lambda_min`` over the precursor families
    (stagnant), and without families ``L/u`` (flowing) or 0 (stagnant).

    feedback (keyword-only, or the system's own model; card TASK-20261027-03
    P3, D8): ``t_s = max(10 T, 20 T_c, 10 T_th)``, ``T_th = max(M_g/hA,
    M_f/(Wc + hA))`` (stagnant ``Wc -> K_s``); a conductance hA = 0 has no
    graphite relaxation time and raises ValueError. With every reactivity
    coefficient exactly 0.0 the neutron response does not see the
    temperatures and the landed rule is returned (the zero short-circuit;
    ``_force_augmented=True``, a test hook, applies the feedback rule)."""
    w = _positive_omega(omega, 'settle_time')
    fb = _resolve_feedback(td, feedback)
    T = 2.0*math.pi/w
    t_s = max(_SETTLE_PERIODS*T, _SETTLE_TAU_FACTOR*_circuit_time(td))
    if fb is None:
        return t_s
    aug = _augmented_of(td, fb)
    if aug.is_zero and not _force_augmented:
        return t_s
    if aug.T_th is None:
        raise ValueError('settle_time: the salt-graphite conductance hA is 0, so '
                         'the graphite temperature has no relaxation time T_th '
                         '(the feedback settle rule needs hA > 0)')
    return max(t_s, _SETTLE_THERMAL_FACTOR*aug.T_th)


def _delay_index(td: TimeDomainSystem, dt: float) -> int | None:
    """The ring-buffer delay ``m = tau/dt`` on a delayed loop, with the R-1
    integer check. None without a delayed loop."""
    if td.loop is None or not td.loop.delayed:
        return None
    tau = float(td.loop.tau_s)
    ratio = tau/dt
    lo = int(math.floor(ratio))
    hi = lo + 1
    cand = None
    for m in (lo, hi):
        if abs(ratio - m) <= _TAU_INT_RTOL*max(abs(ratio), 1.0):
            cand = m
            break
    if cand is None or cand < 1:
        raise ValueError(f"on a closed loop with tau = {tau!r} s the step size "
                         f"dt must satisfy tau/dt an integer (nearly; within "
                         f"1e-12 relative), got tau/dt = {ratio!r} for "
                         f"dt = {dt!r} s")
    return cand


# ---------------------------------------------------------------------------
# D5/D2/D3/D6/D7: one run of the deviation equation
# ---------------------------------------------------------------------------

def _flags_at(td: TimeDomainSystem, omega: float) -> dict:
    """The ``noise_sim`` flags of the D10 pass-through at omega. A per-cell
    system has none (card TASK-20261025-03 D-P3.4): ``verified_band_rad_s``
    None and no ``advected_above_omega_res`` key."""
    if td.cells is not None:
        return dict(verified_band_rad_s=None, note=_CELL_FLAGS_NOTE)
    ns = td.noise_system
    row = spectra.band_flags(np.array([float(omega)]),
                             ns.verified_band_rad_s)
    res = noise_sim.advected_omega_res(ns)
    out = dict(verified_band_rad_s=(float(ns.verified_band_rad_s[0]),
                                    float(ns.verified_band_rad_s[1])),
               below_verified_band=bool(row['below_verified_band'][0]),
               above_verified_band=bool(row['above_verified_band'][0]),
               advected_omega_res=(dict(res) if res is not None else None))
    if res is None:
        out['advected_above_omega_res'] = False
    elif out['advected_omega_res']['omega_res_rad_s'] is None:
        out['advected_above_omega_res'] = None  # every omega unverified (no family)
    else:
        out['advected_above_omega_res'] = \
            bool(omega > res['omega_res_rad_s'])
    return out


def _apply_detectors(td: TimeDomainSystem, dets: tuple, dx_phi: np.ndarray,
                     y0s) -> np.ndarray:
    """Detector outputs (D,) from dphi (G, n): ``own`` divided by the steady
    y0 (card D6)."""
    out = np.empty(len(dets), dtype=complex
                   if np.iscomplexobj(dx_phi) else float)
    if td.cells is not None:
        # a CellDetector is absolute: y = sum_g,i w_gi dphi_gi (D-P3.2)
        for j, d in enumerate(dets):
            out[j] = np.sum(d.weights*dx_phi)
        return out
    ns = td.noise_system
    for j, d in enumerate(dets):
        out[j] = d.apply(ns, dx_phi, None, y0s[j])
    return out


def _steady_values(td: TimeDomainSystem, dets: tuple) -> np.ndarray:
    """The steady detector readings y0 (D,): ``Detector.steady`` on the base
    system; on a per-cell system ``sum_g,i w_gi phi0_gi`` (recorded only,
    never a divisor)."""
    if td.cells is not None:
        return np.array([float(np.sum(d.weights*td.phi0)) for d in dets]) \
            if dets else np.zeros(0)
    return np.array([d.steady(td.noise_system) for d in dets]) \
        if dets else np.zeros(0)


def _run_args(td: TimeDomainSystem, scheme, dt, t_end, linear, detectors,
              window, extra_source, history) -> dict:
    """The run-argument checks of :func:`integrate` (card R-1), in the
    landed order, and the ring-buffer delay m."""
    scheme = _check_scheme(scheme)
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f'dt must be finite and positive (s), got {dt!r}')
    t_end = float(t_end)
    if not (math.isfinite(t_end) and t_end > 0):
        raise ValueError(f't_end must be finite and positive (s), '
                         f'got {t_end!r}')
    if not isinstance(linear, (bool, np.bool_)):
        raise ValueError(f'linear must be a bool, got {linear!r}')
    dets = _check_detectors(detectors, td)
    w0 = w1 = None
    if window is not None:
        try:
            w0, w1 = window
        except (TypeError, ValueError) as exc:
            raise ValueError(f'window must be a (t0, t1) pair, got '
                             f'{window!r}') from exc
        w0 = float(w0)
        w1 = float(w1)
        if not (math.isfinite(w0) and math.isfinite(w1)
                and 0.0 <= w0 < w1 <= t_end):
            raise ValueError(f'window must satisfy 0 <= t0 < t1 <= '
                             f't_end = {t_end!r}, got ({w0!r}, {w1!r})')
    if extra_source is not None and not callable(extra_source):
        raise ValueError('extra_source must be a callable of time '
                         '(a full-state vector hook) or None')
    if history is not None and not callable(history):
        raise ValueError('history must be a callable of time '
                         '(the loop outlet values at t <= 0) or None')
    m = _delay_index(td, dt)          # ring-buffer delay; None otherwise
    return dict(scheme=scheme, dt=dt, t_end=t_end, dets=dets, w0=w0, w1=w1,
                m=m)


def _geometry(dt: float, t_end: float, window, w0, w1) -> dict:
    """Steps, window sample indices and the decimation stride of a run
    (card D7): pure integer arithmetic, shared by every path."""
    steps = int(math.ceil(t_end/dt))
    w_first = w_last = None
    if window is not None:
        tol = 1e-12*t_end
        w_first = max(0, int(math.ceil(w0/dt - 1e-12)))
        while w_first <= steps and w_first*dt < w0 - tol:
            w_first += 1
        w_last = min(steps, int(math.floor(w1/dt + 1e-12)))
        while w_last >= 0 and w_last*dt > w1 + tol:
            w_last -= 1
        if w_last < w_first:
            w_first, w_last = None, None
    n_win = 0 if w_first is None else int(w_last - w_first + 1)
    # ceiling division: steps + 1 samples at stride s keep steps//s + 1 <=
    # _DECIMATE_MAX of them (card D7); a floor division kept up to
    # 2*_DECIMATE_MAX - 1
    stride = max(1, -(-(steps + 1)//_DECIMATE_MAX))
    n_dec = steps//stride + 1
    return dict(steps=steps, w_first=w_first, w_last=w_last, n_win=n_win,
                stride=stride, n_dec=n_dec)


def integrate(td: TimeDomainSystem, mode, forcing, *, dt: float | None = None,
              t_end: float, scheme: str = 'cn', linear: bool = False,
              detectors: object = (), window: object = None,
              extra_source: object = None, history: object = None,
              feedback: object = None, N: int | None = None,
              m: int | None = None, _force_augmented: bool = False,
              _step_residuals: bool = False) -> dict:
    """One run of the deviation equation (card D1, D2, D3, D4, D5, D6, D7,
    D11).

    mode: one ``noise_sim.Mode``. forcing: the amplitude law, a
    :class:`Sinusoid` or a vectorized callable ``a(t)`` (a general law of
    real shapes; advected shapes take ``a(t - x_i/u)``; a complex explicit
    shape takes sinusoids only). dt the step size in s; on a closed loop
    with tau > 0 it satisfies tau/dt an integer within 1e-12 relative (R-1).
    t_end the end time in s (steps ``ceil(t_end/dt)`` from dx(0) = 0).
    scheme 'cn' (of record) or 'be' (a first-order control). linear: False
    keeps the bilinear term dA(t) dx (the multiplicative, nonlinear run);
    True drops it, the linearized system. detectors: ``noise_sim.Detector``
    objects without electronics; ``own`` divided by the steady y0. window:
    (t0, t1) in s or None: every step time inside is stored as a window
    sample; the whole run is stored decimated to at most 1e5 samples.
    extra_source(t): a test hook, a full-state vector (n*(G+C),) added to
    the RHS at t (the manufactured test M-1). history(t): a test hook, the
    loop outlet values (C,) for t <= 0 (zero for the steady start; a
    manufactured test's callable). Returns a dict with ``K``-free values:
    ``t`` and ``y`` of the window samples (``(Tw,)`` and ``(Tw, D)``), the
    decimated samples ``t_all`` and ``dx_all`` (S, n*(G+C)), ``y_all``,
    ``phi0_detectors``, ``m``, ``dt``, ``steps``, ``record`` (the D11
    record, including the environment entry), and the descriptions of the
    forcing plan.

    feedback (keyword-only; card TASK-20261027-03 P3, D8): a
    ``feedback.FeedbackModel`` (or the system's own model): the augmented
    run of the module docstring. mode may then also be a
    ``feedback.InletTemperatureMode`` (flowing systems; refused without a
    model): its forcing ``Wc/(w_0 M_f) a(t)`` on the first salt row, a(t)
    in K (a Sinusoid or a law, e.g. :func:`sampled_law`). With a model,
    extra_source(t) returns the augmented vector (n*(G+C) + 2 n_T,) and on
    a delayed loop history(t) returns (C + 1,), the precursor outlet values
    then the outlet salt temperature (K). Added keys: ``theta`` (Tw, 2 n_T)
    and ``T_outlet`` (Tw,) (the last salt node, K) of the window samples,
    ``theta_all`` (S, 2 n_T) decimated, and ``record['feedback']`` (the
    model, the derived thermal data, the zero short-circuit, the chord
    iteration counts: largest and total, with their step). With every
    reactivity coefficient exactly 0.0 the neutron run is the landed one
    bit for bit and the temperatures follow it; ``_force_augmented=True``
    (a test hook) runs the augmented path anyway.

    _step_residuals (private, keyword-only; card TASK-20261027-03 P3
    addendum, RC-FB): True adds ``step_residuals``, a dict of arrays of
    length ``steps``: ``iterations`` (int64, the chord increments taken),
    ``s_last`` (D8's scaled norm of the accepted increment) and ``s_next``
    (D8's scaled norm of ``d = -lu.solve(R(z_{k+1}))``, the step residual
    evaluated once more at the accepted iterate with the step's ``c`` and
    chord factors: one extra solve per step, no extra factorization).
    Nothing enters ``record`` and the state is not changed. Only on the
    augmented nonlinear path (a feedback model, ``linear=False``, and not
    the zero short-circuit unless ``_force_augmented``); elsewhere it raises
    ValueError. False (the default) adds no arithmetic and no key.

    mode may also be a :class:`VelocityMode` (card TASK-20261025-03 P4a):
    a Sinusoid only, ``linear=True`` only, no feedback, a flowing
    :func:`from_noise_system` system (ValueError otherwise, D-P4.2); the
    forcing ``A Re(phase_s B exp(+i omega t))`` of :func:`velocity_source`,
    no dA (one factorization), and ``record['velocity']`` (k, the options,
    source_inlet, the C0 and B rules).

    The circuit-wide flow-rate change (card TASK-20261025-03 P4b): a
    ``VelocityMode(0.0, loop_transit='modulated')`` (either velocity_form)
    with ``linear=False`` runs the nonlinear system on the fluid clock (the
    module docstring, D-P4.3 to D-P4.5): a :class:`Sinusoid` (p the cosine or
    sine of its start) or a :class:`FlowStep` (p = 1), ``a = amplitude/u0``
    with ``|a| < 1``; the step is set by the fluid clock, ``ds =
    step_size(td, omega, N)`` with ``N=`` (a Sinusoid) or ``ds = tau0/m``
    with ``m=`` (a delayed loop), exactly one of the two; ``dt=`` is refused
    there. Added key ``clock`` (``t`` (steps + 1,) the step times, ``dt``
    (steps,), ``eps`` (steps + 1,) = ``u(t_k)/u0 - 1``, ``loop_time`` (steps
    + 1,) the realized loop time of the fluid entering at t_k (None on a
    tau = 0 loop), ``ds``, ``m``, ``a``) and ``record['clock']``; ``dt`` is
    ds. ``N=`` and ``m=`` are refused on every other run, which takes
    ``dt`` (required there).
    """
    _started = time.perf_counter()
    if not isinstance(_step_residuals, (bool, np.bool_)):
        raise ValueError(f'_step_residuals must be a bool, got {_step_residuals!r}')
    _refuse_attributed(mode)            # card TASK-20261211-02 DV2
    fb = _resolve_feedback(td, feedback)
    if isinstance(mode, VelocityMode):
        # card TASK-20261025-03 D-P4.2: per-cell, stagnant, feedback, a law,
        # linear=False (P4b: the circuit-wide change is accepted nonlinearly)
        _velocity_refusals(td, fb, forcing=forcing, check_law=True, linear=linear,
                           mode=mode)
        if _is_flow_run(mode, linear):
            if _step_residuals:
                _refuse_step_residuals('the fluid-clock run of the circuit-wide '
                                       'flow-rate change')
            return _integrate_flow(td, mode, forcing, dt=dt, N=N, m=m,
                                   t_end=t_end, scheme=scheme,
                                   detectors=detectors, window=window,
                                   extra_source=extra_source, history=history,
                                   started=_started)
    if N is not None or m is not None:
        raise ValueError('N= and m= set the fluid clock of the nonlinear '
                         'circuit-wide flow-rate change only (card '
                         'TASK-20261025-03 P4b, D-P4.3: VelocityMode(0.0, '
                         "loop_transit='modulated'), linear=False); this run "
                         'takes dt=')
    if dt is None:
        raise ValueError('dt (the step size in s) is required')
    if fb is None:
        if _is_inlet(mode):
            raise ValueError('an inlet-temperature mode needs a feedback model: '
                             'pass feedback=... (keyword) or build the system '
                             'with from_noise_system(..., feedback=...)')
        plan, _ = _plan(td, mode, forcing)
        args = _run_args(td, scheme, dt, t_end, linear, detectors, window,
                         extra_source, history)
        if _step_residuals:
            _refuse_step_residuals('feedback=None (the landed solver)')
        out = _integrate_landed(td, plan, mode, args, linear=linear,
                                window=window, extra_source=extra_source,
                                history=history, started=_started)
        if plan.velocity is not None:
            out['record']['velocity'] = dict(plan.velocity_record)
        return out
    aug = _augmented_of(td, fb)
    plan = _plan_any(td, mode, forcing)
    args = _run_args(td, scheme, dt, t_end, linear, detectors, window,
                     extra_source, history)
    if aug.is_zero and not _force_augmented:
        if _step_residuals:
            _refuse_step_residuals('the zero short-circuit (every reactivity '
                                   'coefficient 0.0, no _force_augmented)')
        return _integrate_zero(td, aug, plan, mode, args, linear=linear,
                               window=window, extra_source=extra_source,
                               history=history, started=_started)
    if _step_residuals and linear:
        _refuse_step_residuals('linear=True (one factorization, no chord '
                               'iteration)')
    if _step_residuals:
        return _integrate_feedback(td, aug, plan, mode, args, linear=linear,
                                   window=window, extra_source=extra_source,
                                   history=history, started=_started,
                                   forced=bool(_force_augmented),
                                   step_residuals=True)
    return _integrate_feedback(td, aug, plan, mode, args, linear=linear,
                               window=window, extra_source=extra_source,
                               history=history, started=_started,
                               forced=bool(_force_augmented))


def _refuse_step_residuals(path: str) -> None:
    raise ValueError('_step_residuals=True is allowed only on the augmented '
                     'nonlinear feedback path (a feedback model, linear=False, '
                     f'not the zero short-circuit); refused on {path}')


def _integrate_landed(td: TimeDomainSystem, plan: _ModePlan, mode, args: dict,
                      *, linear, window, extra_source, history, started,
                      step_hook=None) -> dict:
    """The landed run (card TASK-20261025-03 D1-D7, D11), operation for
    operation. step_hook(k, t_k, x, dnu_k, win_index, dec_index), called
    after each step (the zero short-circuit's temperatures), reads the
    state and changes nothing."""
    scheme, dt, t_end, dets = args['scheme'], args['dt'], args['t_end'], \
        args['dets']
    w0, w1, m = args['w0'], args['w1'], args['m']
    N = td.n_state
    nG = td.n*td.G
    G, n, C = td.G, td.n, td.C
    m_vec = td.M.diagonal()
    if td.loop is not None and len(td.loop.rows) != C:
        # the shape contract: one inlet row per precursor family; a length-C
        # inflow may only ever be written into these rows of the full state
        raise ValueError(f'the loop rows ({len(td.loop.rows)}) must be one '
                         f'per precursor family (C = {C})')
    loop_rows = (np.asarray(td.loop.rows, dtype=np.int64)
                 if td.loop is not None else None)

    # step matrix pieces: theta the trapezoidal weight of the scheme; the
    # tau = 0 loop entries act on the operator at both step times (a
    # time-independent entry of A0 + L0)
    theta = 0.5 if scheme == 'cn' else 1.0
    l_zero = _loop_matrix(None if (td.loop is not None and td.loop.delayed)
                          else td.loop, td._sys, 0.0)
    a_base = (td.A0 + l_zero).tocsc()
    left_base = (sp.diags(m_vec/dt, 0, format='csc') + theta*a_base).tocsc()
    a_half = ((1.0 - theta)*a_base).tocsc()   # the RHS's x term (CN: -A0/2)

    needs_dA = plan.has_dA and not linear
    if not needs_dA:
        lu = splu(left_base)

    # ring buffer of the delayed loop outflow: the sample at time j*dt is
    # stored at slot j % (m + 1) (card D3; no interpolation)
    ring = np.zeros((m + 1, C)) if m is not None else None
    y0s = _steady_values(td, dets)

    geo = _geometry(dt, t_end, window, w0, w1)
    steps, w_first, w_last = geo['steps'], geo['w_first'], geo['w_last']
    n_win, stride, n_dec = geo['n_win'], geo['stride'], geo['n_dec']
    t_win = np.empty(n_win if n_win else 0, dtype=float)
    y_win = np.empty((n_win, len(dets))) if n_win else np.empty((0, 0))
    t_all = np.empty(n_dec)
    dx_all = np.empty((n_dec, N))
    y_all = np.empty((n_dec, len(dets)))

    def f_at(t: float):
        dsa, dnu, q = _plan_signals(plan, t, G, n)
        if plan.velocity is None:
            f = _deviation_forcing(td, dsa, dnu, q)
        else:
            # card TASK-20261025-03 P4a: a VelocityMode's source, no dA
            f = _velocity_signal(plan, t)
        if extra_source is not None:
            s = np.asarray(extra_source(t), dtype=complex).ravel()
            if s.shape != (N,):
                raise ValueError('extra_source(t) must return a full-state '
                                 f'vector of length {N}, got {s.shape!r}')
            f = f + s
        return f, dsa, dnu

    coeff = None if td.loop is None else td.loop.coeff

    def ring_read(j: int) -> np.ndarray:
        """C_out at the sample time j*dt from the history (j <= 0) or the
        ring buffer (card D3)."""
        if j <= 0:
            if history is None:
                return np.zeros(C)
            vals = np.asarray(history(j*dt), dtype=float).ravel()
            if vals.shape != (C,):
                raise ValueError('history(t) must return the loop outlet '
                                 f'values, (C,) = ({C},), got {vals.shape!r}')
            return vals
        return ring[j % (m + 1)]

    f_prev, dsa_prev, dnu_prev = f_at(0.0)
    x = np.zeros(N)
    _dec_i = 0
    t_all[_dec_i] = 0.0
    dx_all[_dec_i] = x
    if dets:
        y_all[_dec_i] = _apply_detectors(td, dets, x[:nG].reshape(G, n), y0s)
    _dec_i += 1
    if w_first == 0:
        # window sample 0 is the initial state at t = 0: zero deviation
        # (REV-1504bc4-01; was left uninitialized)
        t_win[0] = 0.0
        if dets:
            y_win[0] = _apply_detectors(td, dets, x[:nG].reshape(G, n), y0s)
    for k in range(steps):
        t_k = (k + 1)*dt
        f_k, dsa_k, dnu_k = f_at(t_k)
        if needs_dA:
            dA_k1 = td.perturb_matrix(dsa_k, dnu_k)
            left = (left_base + (theta*dA_k1).tocsc()).tocsc()
            lu = splu(left)
            if scheme == 'cn':
                dA_prev = td.perturb_matrix(dsa_prev, dnu_prev)
                rhs = (m_vec/dt*x - a_half@x - (theta*dA_prev)@x
                       + 0.5*(f_prev + f_k))
            else:
                # theta = 1: (M/dt + A0 + dA_{k+1}) x_{k+1} = (M/dt) x_k
                # + f_{k+1}; the RHS x term carries no dA_k ((1 - theta) = 0)
                # and the forcing is theta-weighted, f_{k+1} only.
                rhs = m_vec/dt*x + f_k
        else:
            if scheme == 'cn':
                rhs = m_vec/dt*x - a_half@x + 0.5*(f_prev + f_k)
            else:
                rhs = m_vec/dt*x + f_k
        if m is not None:
            # exact loop delay (card D3): the delayed devation C_out read at
            # the step times on both halves
            d_prev = ring_read(k - m)
            d_next = ring_read(k + 1 - m)
            # the loop inflow is a length-C vector; fold it into a full-state
            # vector with the values at the inlet rows td.loop.rows ONLY
            # (rhs has length n*(G+C): a bare subtraction of a length-C
            # vector silently broadcasts the inflow over every flux and
            # precursor row when C == 1, and would do worse for C >= 2)
            inflow = np.zeros(N)
            if scheme == 'cn':
                inflow[loop_rows] = coeff*(d_prev + d_next)
                rhs = rhs - 0.5*inflow
            else:
                inflow[loop_rows] = coeff*d_next
                rhs = rhs - inflow
        x = _lu_solve(lu, rhs)
        if m is not None:
            ring[(k + 1) % (m + 1)] = _real_if_exact(
                x[nG:].reshape(C, n)[:, n - 1])
        f_prev, dsa_prev, dnu_prev = f_k, dsa_k, dnu_k
        in_win = w_first is not None and w_first <= k + 1 <= w_last
        if in_win:
            t_win[k + 1 - w_first] = t_k
            if dets:
                y_win[k + 1 - w_first] = _real_if_exact(_apply_detectors(
                    td, dets, x[:nG].reshape(G, n), y0s))
        dec_slot = None
        if (k + 1) % stride == 0 and _dec_i < n_dec:
            dec_slot = _dec_i
            t_all[_dec_i] = t_k
            dx_all[_dec_i] = _real_if_exact(x)
            if dets:
                y_all[_dec_i] = _real_if_exact(_apply_detectors(
                    td, dets, x[:nG].reshape(G, n), y0s))
            _dec_i += 1
        if step_hook is not None:
            step_hook(k, t_k, x, dnu_k,
                      (k + 1 - w_first) if in_win else None, dec_slot)
    wall = time.perf_counter() - started
    record = dict(
        inputs=dict(mode=mode.describe(),
                    forcing=(plan.sinusoid.describe() if plan.sinusoid
                             is not None else dict(kind='law')),
                    dt=dt, t_end=t_end, scheme=scheme, linear=bool(linear),
                    window=(None if window is None else [w0, w1]),
                    extra_source=extra_source is not None,
                    history=history is not None),
        base=td.base, k_fv=td.k_fv, scheme=scheme,
        N=(None if plan.omega is None
           else int(round(2.0*math.pi/plan.omega/dt))),
        dt=dt, m=m, t_s=(None if plan.omega is None
                         else settle_time(td, plan.omega)),
        window=(None if window is None else [float(w0), float(w1)]),
        steps=steps, wall_time_s=wall,
        flags=(None if plan.omega is None else _flags_at(td, plan.omega)),
        environment=environment())
    if td.cells is not None:
        # card TASK-20261025-03 D-P3.3, D-P3.4: the settle rule used and the
        # per-cell system's description
        record['settle_rule'] = td.cells.settle_rule
        record['system'] = td.describe()
    return dict(t=t_win, y=y_win, t_all=t_all, dx_all=dx_all, y_all=y_all,
                y0=y0s, m=m, dt=dt, steps=steps,
                phase_start=(plan.start if plan.sinusoid is not None else None),
                record=record)


# ---------------------------------------------------------------------------
# TASK-20261025-03 P4b: the nonlinear circuit-wide flow-rate change u(t) on the
# fluid clock (D-P4.3 to D-P4.5)
# ---------------------------------------------------------------------------

_CLOCK_RTOL = 1e-14           # |s(t_k) - k ds| <= 1e-14 max(k ds, ds) (D-P4.3)
_CLOCK_MAXIT = 100            # bracketed Newton iterations per step time, at most
_FLOW_RULE = ('M d(dx)/dt + A0 dx + eps(t) A_u (x0 + dx) + Lam(t) = extra(t); eps = '
              'u(t)/u0 - 1 = a p(t); A_u the u0-proportional entries of A0 (precursor '
              'rows: +u0/dx_j diagonal, -u0/dx_j sub-diagonal; tau = 0 loop: the '
              'recycle entry -(u0/dx_0) r); x0 = (phi0, C0); Lam_i = -(r/dx_0)[u(t) '
              'exp(-lambda_i tau(t)) (C0_i,out + dC_i,out(t - tau(t))) - u0 '
              'exp(-lambda_i tau0) C0_i,out] on the inlet row of family i (delayed '
              'loop); CN on [t_k, t_(k+1)] with the operator at both ends')
_CLOCK_RULE = ('fluid clock s(t) = int_0^t u/u0 dt\' (s = t for t <= 0); ds = '
               'step_size(td, omega, N) or tau0/m; t_k = k ds + delta_k, delta_k the '
               'root of delta + a S(k ds + delta) = 0 (bracketed Newton); dt_k = ds + '
               'delta_(k+1) - delta_k; loop time tau_k = tau0 + delta_k - delta_(k-m) '
               '(delta_j = 0 for j <= 0)')


def _check_m(m) -> int:
    """The steps per loop transit of the fluid clock: an integer >= 1."""
    if isinstance(m, (bool, np.bool_)):
        raise ValueError(f'm must be an integer >= 1 (steps per loop transit), got {m!r}')
    try:
        mi = int(m)
    except (TypeError, ValueError):
        raise ValueError(f'm must be an integer >= 1 (steps per loop transit), '
                         f'got {m!r}') from None
    if mi != m or mi < 1:
        raise ValueError(f'm must be an integer >= 1 (steps per loop transit), got {m!r}')
    return mi


def _flow_law(forcing):
    """(p, S, describe) of the flow-rate law (card D-P4.3): p(t) the relative
    flow change per unit a for t >= 0 and S(t) = int_0^t p: a Sinusoid's
    cosine start p = cos(w t), S = sin(w t)/w; its sine start p = sin(w t),
    S = 2 sin(w t/2)^2/w (= (1 - cos(w t))/w without cancellation); a
    FlowStep p = 1, S = t. Scalar libm (math) evaluations."""
    if isinstance(forcing, FlowStep):
        return (lambda t: 1.0), (lambda t: t), dict(
            kind='flow_step', p='1', S='t')
    w = float(forcing.omega)
    if forcing.start == 'cos':
        return (lambda t: math.cos(w*t)), (lambda t: math.sin(w*t)/w), dict(
            kind='sinusoid', start='cos', p='cos(omega t)', S='sin(omega t)/omega')

    def S_sin(t):
        h = math.sin(0.5*w*t)
        return 2.0*h*h/w
    return (lambda t: math.sin(w*t)), S_sin, dict(
        kind='sinusoid', start='sin', p='sin(omega t)',
        S='2 sin(omega t/2)^2/omega')


def _fluid_clock(a: float, ds: float, steps: int, p, S) -> dict:
    """The fluid clock's step times (card D-P4.3): ``t_k = k ds + delta_k``,
    k = 0..steps, ``delta_k`` the root of ``f(delta) = delta + a S(k ds +
    delta)`` (f' = 1 + a p >= 1 - |a| > 0), by Newton kept inside the bracket
    of the root (bisection when a step leaves it), stopped when the step is
    within 4 eps of max(k ds, ds); ValueError when the residual exceeds
    1e-14 max(k ds, ds) or 100 iterations do not converge. With a = 0 every
    delta_k is 0.0 exactly."""
    delta = np.zeros(steps + 1)
    margin = 1.0 - abs(a)
    resid_max = 0.0
    it_max = 0
    eps = np.finfo(float).eps
    for k in range(1, steps + 1):
        t0 = k*ds
        f = a*S(t0)
        if f == 0.0:
            continue
        lo, hi = ((-f/margin, 0.0) if f > 0.0 else (0.0, -f/margin))
        d = 0.0
        scale = max(abs(t0), ds)
        tol = 4.0*eps*scale
        converged = False
        for it in range(1, _CLOCK_MAXIT + 1):
            cand = d - f/(1.0 + a*p(t0 + d))
            if not (lo <= cand <= hi):
                cand = 0.5*(lo + hi)
            step = cand - d
            d = cand
            f = d + a*S(t0 + d)
            if f > 0.0:
                hi = d
            elif f < 0.0:
                lo = d
            if f == 0.0 or abs(step) <= tol or (hi - lo) <= tol:
                converged = True
                break
        it_max = max(it_max, it)
        rel = abs(f)/scale
        if not converged or rel > _CLOCK_RTOL:
            raise ValueError(f'fluid clock: the root of s(t_k) = k ds did not converge '
                             f'at step {k} (t ~ {t0 + d!r} s): residual {rel!r} of '
                             f'max(k ds, ds) after {it} iterations (bound '
                             f'{_CLOCK_RTOL!r})')
        resid_max = max(resid_max, rel)
        delta[k] = d
    return dict(delta=delta, resid_max=resid_max, it_max=it_max)


def _advection_matrix(td: TimeDomainSystem) -> sp.csc_matrix:
    """A_u (card P4b): the u0-proportional entries of the block A0 (+ L0 on a
    tau = 0 loop), real csc: on every family's precursor rows ``+u0/dx_j`` on
    the diagonal and ``-u0/dx_j`` on the sub-diagonal (j >= 1), the
    ``rates`` of ``transport.precursor_operator``; on a tau = 0 loop the
    recycle entry ``-(u0/dx_0) r`` at (inlet row, last cell)."""
    ns = td.noise_system
    n, G, C = td.n, td.G, td.C
    N = td.n_state
    rates = float(ns.u)/td.mesh.cell_widths
    rows, cols, vals = [], [], []
    j = np.arange(n)
    for i in range(C):
        base = (G + i)*n
        rows.append(base + j)
        cols.append(base + j)
        vals.append(rates)
        if n > 1:
            rows.append(base + j[1:])
            cols.append(base + j[1:] - 1)
            vals.append(-rates[1:])
    if td.loop is not None and not td.loop.delayed:
        rate0 = float(ns.u)/float(td.mesh.cell_widths[0])
        r = float(td.loop.return_fraction)
        for i in range(C):
            rows.append(np.array([(G + i)*n]))
            cols.append(np.array([(G + i)*n + n - 1]))
            vals.append(np.array([-rate0*r]))
    if not rows:
        return sp.csc_matrix((N, N))
    return sp.csc_matrix((np.concatenate(vals),
                          (np.concatenate(rows).astype(np.int64),
                           np.concatenate(cols).astype(np.int64))),
                         shape=(N, N)).tocsc()


def _on_pattern(pat: sp.csc_matrix, X) -> np.ndarray:
    """The entries of X aligned with the (sorted) csc pattern pat (every
    entry of X lies in pat)."""
    Nr = pat.shape[0]
    X = sp.coo_matrix(X)
    keep = np.asarray(X.data) != 0
    X = sp.coo_matrix((np.asarray(X.data)[keep], (X.row[keep], X.col[keep])),
                      shape=X.shape)
    pc = np.repeat(np.arange(pat.shape[1], dtype=np.int64), np.diff(pat.indptr))
    keys = pc*Nr + pat.indices.astype(np.int64)
    xk = X.col.astype(np.int64)*Nr + X.row.astype(np.int64)
    pos = np.searchsorted(keys, xk)
    if np.any(pos >= keys.size) or np.any(keys[np.minimum(pos, keys.size - 1)] != xk):
        raise ValueError('internal: an entry lies outside the step-matrix pattern')
    out = np.zeros(pat.nnz)
    np.add.at(out, pos, np.asarray(X.data, dtype=float))
    return out


def _integrate_flow(td: TimeDomainSystem, mode: VelocityMode, forcing, *, dt, N,
                    m, t_end, scheme, detectors, window, extra_source, history,
                    started) -> dict:
    """The nonlinear circuit-wide flow-rate change on the fluid clock (card
    TASK-20261025-03 P4b, D-P4.3 to D-P4.5; the module docstring)."""
    if dt is not None:
        raise ValueError('dt= is refused for the nonlinear circuit-wide flow-rate '
                         'change (card D-P4.5): the step is set by the fluid clock '
                         'ds; pass N (or m, the steps per loop transit)')
    ns = td.noise_system
    loop = td.loop
    if loop is None:
        raise ValueError("the circuit-wide flow-rate change (loop_transit="
                         "'modulated') needs a loop: an open inlet is refused")
    u0 = float(ns.u)
    amp = float(forcing.amplitude)
    a = amp/u0
    if not abs(a) < 1.0:
        raise ValueError(f'the flow-rate change needs |a| = |amplitude/u0| < 1 (card '
                         f'D-P4.5: u(t) = u0 (1 + a p(t)) must stay positive), got '
                         f'a = {a!r} (amplitude {amp!r} cm/s, u0 {u0!r} cm/s)')
    scheme = _check_scheme(scheme)
    if (N is None) == (m is None):
        raise ValueError('the fluid clock takes exactly one of N (steps per period '
                         'of a Sinusoid, ds = step_size(td, omega, N)) or m (steps '
                         'per loop transit, ds = tau0/m)')
    if isinstance(forcing, FlowStep) and N is not None:
        raise ValueError('a FlowStep has no period: pass m (steps per loop transit), '
                         'not N')
    if m is not None:
        if not loop.delayed:
            raise ValueError('m= needs a delayed loop (tau0 > 0): on a tau = 0 loop '
                             'pass N with a Sinusoid')
        Nn = None
        mm = _check_m(m)
        ds = float(loop.tau_s)/float(mm)
    else:
        Nn = _check_N(N, 'N')
        ds = step_size(td, float(forcing.omega), Nn)
    args = _run_args(td, scheme, ds, t_end, False, detectors, window,
                     extra_source, history)
    t_end, dets = args['t_end'], args['dets']
    w0, w1, md = args['w0'], args['w1'], args['m']
    p, S, law_desc = _flow_law(forcing)

    Ns = td.n_state
    G, n, C = td.G, td.n, td.C
    nG = n*G
    m_vec = td.M.diagonal()
    if len(loop.rows) != C:
        raise ValueError(f'the loop rows ({len(loop.rows)}) must be one per '
                         f'precursor family (C = {C})')
    loop_rows = np.asarray(loop.rows, dtype=np.int64)

    # the clock (D-P4.3): steps to s(t_end), the step times, dt_k, eps_k
    steps = int(math.ceil((t_end + a*S(t_end))/ds))
    clk = _fluid_clock(a, ds, steps, p, S)
    delta = clk['delta']
    kk = np.arange(steps + 1, dtype=float)
    t_k = kk*ds + delta
    dts = ds + (delta[1:] - delta[:-1])
    eps_k = np.array([a*p(float(t)) for t in t_k])
    if not np.all(dts > 0.0):
        raise ValueError('fluid clock: a step size dt_k <= 0')

    # the operator pieces (A0 + L0 for tau = 0, A_u, x0)
    l_zero = _loop_matrix(None if loop.delayed else loop, ns, 0.0)
    a_base = _real_of((td.A0 + l_zero).tocsc(), 'A0 + L0')
    A_u = _advection_matrix(td)
    C0 = _steady_precursors(td)
    x0 = np.concatenate([np.asarray(td.phi0, dtype=float).ravel(), C0.ravel()])
    v_adv = A_u@x0
    pat = (sp.diags(np.ones(Ns), 0, format='csc') + abs(a_base) + abs(A_u)).tocsc()
    pat.sort_indices()
    m_pat = _on_pattern(pat, sp.diags(m_vec, 0, format='csc'))
    a_pat = _on_pattern(pat, a_base)
    u_pat = _on_pattern(pat, A_u)
    theta = 0.5 if scheme == 'cn' else 1.0

    delayed = md is not None
    C0_out = C0[:, n - 1].copy() if C > 0 else np.zeros(0)
    coeff0 = np.asarray(loop.coeff, dtype=float)
    lam = np.array([float(pr['lambda']) for pr in ns.precursors])
    tau0 = float(loop.tau_s)

    def d_of(j: int) -> float:
        return float(delta[j]) if j > 0 else 0.0

    def g_at(k: int) -> np.ndarray:
        """(1 + eps_k) coeff0 exp(-lambda (delta_k - delta_(k-m))): the inlet
        coupling at t_k (u(t_k)/u0 times the decay over the realized loop
        time)."""
        dd = d_of(k) - d_of(k - md)
        return (1.0 + eps_k[k])*(coeff0*np.exp(-lam*dd))

    def f_at(k: int) -> np.ndarray:
        """The source at t_k: -eps_k A_u x0 and, on a delayed loop, -(g_k -
        coeff0) C0_out on the inlet rows; plus extra_source(t_k)."""
        f = -eps_k[k]*v_adv
        if delayed:
            f = f.copy()
            f[loop_rows] -= (g_at(k) - coeff0)*C0_out
        if extra_source is not None:
            s = np.asarray(extra_source(float(t_k[k])), dtype=complex).ravel()
            if s.shape != (Ns,):
                raise ValueError('extra_source(t) must return a full-state '
                                 f'vector of length {Ns}, got {s.shape!r}')
            f = f + s
        return f

    ring = np.zeros((md + 1, C)) if delayed else None
    y0s = _steady_values(td, dets)

    def ring_read(j: int) -> np.ndarray:
        if j <= 0:
            if history is None:
                return np.zeros(C)
            vals = np.asarray(history(j*ds), dtype=float).ravel()
            if vals.shape != (C,):
                raise ValueError('history(t) must return the loop outlet '
                                 f'values, (C,) = ({C},), got {vals.shape!r}')
            return vals
        return ring[j % (md + 1)]

    tol = 1e-12*t_end
    w_first = w_last = None
    if window is not None:
        w_first = int(np.searchsorted(t_k, w0 - tol, side='left'))
        w_last = int(np.searchsorted(t_k, w1 + tol, side='right')) - 1
        if w_last < w_first:
            w_first = w_last = None
    n_win = 0 if w_first is None else int(w_last - w_first + 1)
    stride = max(1, -(-(steps + 1)//_DECIMATE_MAX))
    n_dec = steps//stride + 1
    t_win = np.empty(n_win, dtype=float)
    y_win = np.empty((n_win, len(dets))) if n_win else np.empty((0, 0))
    t_all = np.empty(n_dec)
    dx_all = np.empty((n_dec, Ns))
    y_all = np.empty((n_dec, len(dets)))

    x = np.zeros(Ns)
    t_all[0] = 0.0
    dx_all[0] = x
    if dets:
        y_all[0] = _apply_detectors(td, dets, x[:nG].reshape(G, n), y0s)
    _dec_i = 1
    if w_first == 0:
        t_win[0] = 0.0
        if dets:
            y_win[0] = _apply_detectors(td, dets, x[:nG].reshape(G, n), y0s)
    f_prev = f_at(0)
    g_prev = g_at(0) if delayed else None
    for k in range(steps):
        dtk = float(dts[k])
        e_prev, e_next = float(eps_k[k]), float(eps_k[k + 1])
        f_next = f_at(k + 1)
        data = m_pat/dtk + theta*(a_pat + e_next*u_pat)
        lu = splu(sp.csc_matrix((data, pat.indices, pat.indptr), shape=(Ns, Ns)))
        if scheme == 'cn':
            ax = a_base@x + e_prev*(A_u@x)
            rhs = m_vec/dtk*x - 0.5*ax + 0.5*(f_prev + f_next)
        else:
            rhs = m_vec/dtk*x + f_next
        g_next = None
        if delayed:
            g_next = g_at(k + 1)
            inflow = np.zeros(Ns)
            if scheme == 'cn':
                inflow[loop_rows] = g_prev*ring_read(k - md) \
                    + g_next*ring_read(k + 1 - md)
                rhs = rhs - 0.5*inflow
            else:
                inflow[loop_rows] = g_next*ring_read(k + 1 - md)
                rhs = rhs - inflow
        x = _lu_solve(lu, rhs)
        if delayed:
            ring[(k + 1) % (md + 1)] = _real_if_exact(x[nG:].reshape(C, n)[:, n - 1])
        f_prev, g_prev = f_next, g_next
        tk1 = float(t_k[k + 1])
        if w_first is not None and w_first <= k + 1 <= w_last:
            t_win[k + 1 - w_first] = tk1
            if dets:
                y_win[k + 1 - w_first] = _real_if_exact(_apply_detectors(
                    td, dets, x[:nG].reshape(G, n), y0s))
        if (k + 1) % stride == 0 and _dec_i < n_dec:
            t_all[_dec_i] = tk1
            dx_all[_dec_i] = _real_if_exact(x)
            if dets:
                y_all[_dec_i] = _real_if_exact(_apply_detectors(
                    td, dets, x[:nG].reshape(G, n), y0s))
            _dec_i += 1
    wall = time.perf_counter() - started

    loop_time = None
    lt_rec = None
    if delayed:
        loop_time = np.array([tau0 + (d_of(k) - d_of(k - md))
                              for k in range(steps + 1)])
        after = loop_time[md:] if steps >= md else loop_time[:0]
        lt_rec = dict(all_steps=[float(loop_time.min()), float(loop_time.max())],
                      after_first_transit=(None if after.size == 0 else
                                           [float(after.min()), float(after.max())]),
                      tau0_s=tau0)
    omega = (float(forcing.omega) if isinstance(forcing, Sinusoid) else None)
    clock_rec = dict(rule=_CLOCK_RULE, ds=ds, m=md, N=Nn, a=a, u0_cm_s=u0,
                     law=law_desc, steps=steps,
                     dt_min=float(dts.min()) if dts.size else None,
                     dt_max=float(dts.max()) if dts.size else None,
                     realized_loop_time_s=lt_rec,
                     root_residual_max=clk['resid_max'],
                     root_iterations_max=clk['it_max'],
                     root_rtol=_CLOCK_RTOL)
    record = dict(
        inputs=dict(mode=mode.describe(), forcing=forcing.describe(),
                    N=Nn, m=(None if m is None else int(m)), t_end=t_end,
                    scheme=scheme, linear=False,
                    window=(None if window is None else [w0, w1]),
                    extra_source=extra_source is not None,
                    history=history is not None),
        base=td.base, k_fv=td.k_fv, scheme=scheme, N=Nn, dt=ds, m=md,
        t_s=(None if omega is None else settle_time(td, omega)),
        window=(None if window is None else [float(w0), float(w1)]),
        steps=steps, wall_time_s=wall,
        flags=(None if omega is None else _flags_at(td, omega)),
        environment=environment(), clock=clock_rec,
        velocity=dict(mode=mode.describe(), nonlinear=True,
                      relative_amplitude_a=a, u0_cm_s=u0,
                      rule=_FLOW_RULE, C0_rule=_C0_RULE,
                      note=('the advective and conservative forms are the same '
                            'nonlinear system at k = 0, modulated')))
    clock = dict(t=t_k, dt=dts, eps=eps_k, loop_time=loop_time, ds=ds, m=md, a=a)
    return dict(t=t_win, y=y_win, t_all=t_all, dx_all=dx_all, y_all=y_all,
                y0=y0s, m=md, dt=ds, steps=steps,
                phase_start=(forcing.start if isinstance(forcing, Sinusoid)
                             else None),
                clock=clock, record=record)


# ---------------------------------------------------------------------------
# TASK-20261027-03 P3, D8: the runs with feedback
# ---------------------------------------------------------------------------

def _extra_full(extra_source, NZ: int):
    """The augmented extra-source hook's value at t, real (NZ,)."""
    def get(t):
        s = np.asarray(extra_source(t), dtype=complex).ravel()
        if s.shape != (NZ,):
            raise ValueError('with feedback, extra_source(t) must return the '
                             f'augmented state vector of length {NZ} (the '
                             f'neutron and precursor rows, then 2 n_T thermal '
                             f'rows), got {s.shape!r}')
        if np.any(s.imag != 0):
            raise ValueError('with feedback, extra_source(t) must be real')
        return np.ascontiguousarray(s.real)
    return get


def _history_full(history, C: int):
    """The augmented history hook's value at t, (C + 1,): the precursor
    outlet values then the outlet salt temperature (K)."""
    def get(t):
        vals = np.asarray(history(t), dtype=float).ravel()
        if vals.shape != (C + 1,):
            raise ValueError('with feedback on a delayed loop, history(t) must '
                             'return (C + 1,) = '
                             f'({C + 1},): the precursor outlet values then the '
                             f'outlet salt temperature (K), got {vals.shape!r}')
        return vals
    return get


def _thermal_record(td, aug, plan, *, linear, zero, forced, chord) -> dict:
    """record['feedback'] of a run with feedback."""
    ns = td.noise_system
    tres = _fbm.thermal_omega_res(ns, aug.feedback)
    above = (None if tres is None or plan.omega is None
             else bool(plan.omega > tres['omega_T_rad_s']))
    return dict(augmented=aug.describe(), zero_short_circuit=bool(zero),
                forced_augmented=bool(forced), linear=bool(linear),
                inlet_mode=bool(plan.inlet),
                scheme_note=('the thermal rows stepped after the landed neutron '
                             'run (block forward substitution; every coefficient '
                             '0.0)' if zero else
                             'the augmented system, one factorization per run'
                             if linear else
                             'the augmented system, chord-Newton per step (one '
                             'splu of M_a/dt + theta_s (A_a + J_N(z_pred)))'),
                convergence=(None if (zero or linear) else dict(
                    rule=('s_j = max(|d dx|_inf/|x0|_inf, |d theta|_inf/dT_core) '
                          '<= 1e-12, or <= 1e-10 and > s_{j-1}/2; at most 30'),
                    x0_inf=aug.x0_inf, theta_scale_K=aug.theta_scale)),
                chord=chord, thermal_omega_res=tres,
                thermal_above_omega_res=above)


def _bilinear(aug: AugmentedSystem, td: TimeDomainSystem, z: np.ndarray,
              dsa_m: np.ndarray, dnu_m: np.ndarray, out: np.ndarray) -> np.ndarray:
    """N(z, t) (card D8) into out (NZ,): ``(dA_m(t) + dA_T(theta)) dx`` on
    the neutron and precursor rows, ``-(rate_j/Pi0) sum_{i in N_j} sum_g
    dnu_tot,g,i dphi_g,i dx_i`` on the thermal rows."""
    st = aug.setup
    G, n, nT, N = td.G, td.n, aug.n_nodes, aug.n_state
    nG = n*G
    node = st['partition']['node_of_cell']
    dphi = z[:nG].reshape(G, n)
    Tc = z[N:N + nT][node]
    Gc = z[N + nT:][node]
    dsa_T, dnf = st['dsa'], st['dnf']
    dsa_tot = dsa_m + dsa_T[0][:, None]*Tc[None, :] + dsa_T[1][:, None]*Gc[None, :]
    dnu_tot = dnu_m + dnf[0][:, None]*Tc[None, :] + dnf[1][:, None]*Gc[None, :]
    prod = dnu_tot*dphi
    prompt = (1.0 - td.betas.sum(axis=0)) @ prod              # (n,)
    out[:nG] = (dsa_tot*dphi - td.chi_p*prompt[None, :]).ravel()
    out[nG:N] = (-(td.betas @ prod)).ravel()
    dx = np.asarray(td.mesh.cell_widths, dtype=float)
    q = _fbm._node_sum(node, nT, (prod*dx[None, :]).sum(axis=0))/st['Pi0']
    out[N:N + nT] = -st['rates']['power_salt']*q
    out[N + nT:] = -st['rates']['power_graphite']*q
    return out


class _JacobianPattern:
    """The fixed sparsity pattern of J_N (card D8) and its value assembly.

    Blocks: (1) the neutron and precursor rows on the flux columns (the
    pattern of perturb_matrix, every group pair and family); (2) those rows
    on the theta columns c*n_T + node(i); (3) the thermal rows on the flux
    columns; (4) the thermal rows on the theta columns (diagonal per node)."""

    def __init__(self, aug: AugmentedSystem, td: TimeDomainSystem):
        st = aug.setup
        G, n, C, nT, N = td.G, td.n, td.C, aug.n_nodes, aug.n_state
        self.G, self.n, self.C, self.nT, self.N = G, n, C, nT, N
        self.NZ = N + 2*nT
        node = st['partition']['node_of_cell']
        self.node = node
        cell = np.arange(n)
        r, c = [], []
        # (1a) absorption: own diagonal
        for g in range(G):
            r.append(g*n + cell)
            c.append(g*n + cell)
        # (1b) prompt fission: row g, column h
        for g in range(G):
            for h in range(G):
                r.append(g*n + cell)
                c.append(h*n + cell)
        # (1c) births: precursor row i, column h
        for i in range(C):
            for h in range(G):
                r.append((G + i)*n + cell)
                c.append(h*n + cell)
        # (2) theta columns of the neutron and precursor rows
        for ch in range(2):
            for g in range(G + C):
                r.append(g*n + cell)
                c.append(N + ch*nT + node)
        # (3) thermal rows on the flux columns
        for part in range(2):
            for g in range(G):
                r.append(N + part*nT + node)
                c.append(g*n + cell)
        # (4) thermal rows on the theta columns (node diagonal)
        j = np.arange(nT)
        for part in range(2):
            for ch in range(2):
                r.append(N + part*nT + j)
                c.append(N + ch*nT + j)
        self.rows = np.concatenate(r).astype(np.int64)
        self.cols = np.concatenate(c).astype(np.int64)
        self.dx = np.asarray(td.mesh.cell_widths, dtype=float)
        self.prompt_factor = 1.0 - td.betas.sum(axis=0)          # (G,)
        self.betas = td.betas
        self.chi = td.chi_p
        self.dsa = st['dsa']
        self.dnf = st['dnf']
        self.Pi0 = st['Pi0']
        self.rs = np.asarray(st['rates']['power_salt'], dtype=float)*np.ones(nT)
        self.rg = np.asarray(st['rates']['power_graphite'], dtype=float)*np.ones(nT)

    def bilinear(self, z: np.ndarray, dsa_m: np.ndarray, dnu_m: np.ndarray,
                 out: np.ndarray) -> np.ndarray:
        """N(z, t) into out, as :func:`_bilinear` (cached arrays)."""
        G, n, nT, N = self.G, self.n, self.nT, self.N
        nG = n*G
        node = self.node
        dphi = z[:nG].reshape(G, n)
        Tc = z[N:N + nT][node]
        Gc = z[N + nT:][node]
        dsa_tot = dsa_m + self.dsa[0][:, None]*Tc + self.dsa[1][:, None]*Gc
        dnu_tot = dnu_m + self.dnf[0][:, None]*Tc + self.dnf[1][:, None]*Gc
        prod = dnu_tot*dphi
        prompt = self.prompt_factor @ prod
        out[:nG] = (dsa_tot*dphi - self.chi*prompt).ravel()
        out[nG:N] = (-(self.betas @ prod)).ravel()
        q = np.bincount(node, weights=(prod*self.dx).sum(axis=0),
                        minlength=nT)/self.Pi0
        out[N:N + nT] = -self.rs*q
        out[N + nT:] = -self.rg*q
        return out

    def bind(self, left_base: sp.csc_matrix, theta_s: float) -> None:
        """Precompute the step matrix's pattern: left_base plus J_N's
        pattern (summed duplicates, sorted indices), the positions of
        left_base's entries and of J_N's COO entries in it."""
        NZ = self.NZ
        base = sp.csc_matrix(left_base, dtype=float)
        base.sum_duplicates()
        base.sort_indices()
        pat = sp.csc_matrix((np.ones(self.rows.size), (self.rows, self.cols)),
                            shape=(NZ, NZ))
        P = (sp.csc_matrix((np.ones(base.nnz), base.indices, base.indptr),
                           shape=(NZ, NZ)) + pat).tocsc()
        P.sum_duplicates()
        P.sort_indices()
        cols_P = np.repeat(np.arange(NZ, dtype=np.int64), np.diff(P.indptr))
        keys_P = cols_P*NZ + P.indices.astype(np.int64)
        cols_b = np.repeat(np.arange(NZ, dtype=np.int64), np.diff(base.indptr))
        keys_b = cols_b*NZ + base.indices.astype(np.int64)
        self._indices = P.indices.copy()
        self._indptr = P.indptr.copy()
        self._base_data = np.zeros(P.nnz)
        self._base_data[np.searchsorted(keys_P, keys_b)] = base.data
        self._map = np.searchsorted(keys_P, self.cols*NZ + self.rows)
        self._nnz = P.nnz
        self._theta_s = float(theta_s)

    def step_matrix(self, z: np.ndarray, dsa_m: np.ndarray,
                    dnu_m: np.ndarray) -> sp.csc_matrix:
        """left_base + theta_s J_N(z) on the bound pattern (csc)."""
        data = self._base_data + np.bincount(
            self._map, weights=self._theta_s*self.values(z, dsa_m, dnu_m),
            minlength=self._nnz)
        return sp.csc_matrix((data, self._indices, self._indptr),
                             shape=(self.NZ, self.NZ))

    def matrix(self, z: np.ndarray, dsa_m: np.ndarray, dnu_m: np.ndarray) \
            -> sp.csc_matrix:
        """J_N(z) at the mode's deltas dsa_m, dnu_m (csc)."""
        return sp.csc_matrix((self.values(z, dsa_m, dnu_m),
                              (self.rows, self.cols)), shape=(self.NZ, self.NZ))

    def values(self, z: np.ndarray, dsa_m: np.ndarray, dnu_m: np.ndarray) \
            -> np.ndarray:
        """J_N's entries in the order of (rows, cols)."""
        G, n, C, nT, N = self.G, self.n, self.C, self.nT, self.N
        nG = n*G
        node = self.node
        dphi = z[:nG].reshape(G, n)
        Tc = z[N:N + nT][node]
        Gc = z[N + nT:][node]
        dsa_tot = (dsa_m + self.dsa[0][:, None]*Tc[None, :]
                   + self.dsa[1][:, None]*Gc[None, :])
        dnu_tot = (dnu_m + self.dnf[0][:, None]*Tc[None, :]
                   + self.dnf[1][:, None]*Gc[None, :])
        v = []
        v.extend(dsa_tot[g] for g in range(G))                     # (1a)
        for g in range(G):                                         # (1b)
            for h in range(G):
                v.append(-self.chi[g]*self.prompt_factor[h]*dnu_tot[h])
        for i in range(C):                                         # (1c)
            for h in range(G):
                v.append(-float(self.betas[i, h])*dnu_tot[h])
        for ch in range(2):                                        # (2)
            dsa_c, dnf_c = self.dsa[ch], self.dnf[ch]
            pr = (self.prompt_factor[:, None]*dnf_c[:, None]*dphi).sum(axis=0)
            for g in range(G):
                v.append(dsa_c[g]*dphi[g] - self.chi[g]*pr)
            for i in range(C):
                v.append(-((self.betas[i]*dnf_c)[:, None]*dphi).sum(axis=0))
        scale = self.dx/self.Pi0
        for rate in (self.rs, self.rg):                            # (3)
            rn = rate[node]
            for g in range(G):
                v.append(-rn*dnu_tot[g]*scale)
        for rate in (self.rs, self.rg):                            # (4)
            for ch in range(2):
                s = _fbm._node_sum(node, nT, (self.dnf[ch][:, None]*dphi
                                              ).sum(axis=0)*scale)
                v.append(-rate*s)
        return np.concatenate(v)


def _integrate_zero(td, aug, plan, mode, args, *, linear, window, extra_source,
                    history, started) -> dict:
    """The zero short-circuit (every reactivity coefficient exactly 0.0):
    the landed neutron run, bit for bit, with the thermal rows stepped
    after each neutron step by the same scheme (the augmented step's block
    forward substitution: B_T = 0 and no feedback power term)."""
    scheme, dt, dets, m = args['scheme'], args['dt'], args['dets'], args['m']
    G, n, C = td.G, td.n, td.C
    N, nT = aug.n_state, aug.n_nodes
    NZ = N + 2*nT
    nG = n*G
    st = aug.setup
    theta_s = 0.5 if scheme == 'cn' else 1.0
    ex = _extra_full(extra_source, NZ) if extra_source is not None else None
    hist = _history_full(history, C) if history is not None else None
    ts_loop = aug.thermal_loop
    Ts = aug.T0
    if ts_loop is not None and m is None:
        # tau_L = 0: the thermal loop entry is an entry of the step matrix
        Ts = (Ts + sp.csc_matrix(([ts_loop[2]], ([0], [nT - 1])),
                                 shape=(2*nT, 2*nT))).tocsc()
    left_T = (sp.identity(2*nT, format='csc')/dt + theta_s*Ts).tocsc()
    lu_T = splu(left_T)
    half_T = ((1.0 - theta_s)*Ts).tocsc()
    Pmat = st['Pmat']
    rs = np.asarray(st['rates']['power_salt'], dtype=float)*np.ones(nT)
    rg = np.asarray(st['rates']['power_graphite'], dtype=float)*np.ones(nT)
    node = st['partition']['node_of_cell']
    dxw = np.asarray(td.mesh.cell_widths, dtype=float)

    def g_at(t, x, dnu):
        """The thermal rows' right side at t from the neutron state x."""
        p = np.asarray(Pmat@x, dtype=float)
        if not linear and np.any(dnu != 0.0):
            prod = (np.asarray(dnu, dtype=float)*x[:nG].reshape(G, n)).sum(axis=0)
            p = p + _fbm._node_sum(node, nT, prod*dxw)/st['Pi0']
        out = np.concatenate([rs*p, rg*p])
        out = out + _thermal_forcing(aug, plan, t, dnu, td.phi0)
        if ex is not None:
            out = out + ex(t)[N:]
        return out

    geo = _geometry(dt, args['t_end'], window, args['w0'], args['w1'])
    n_win, n_dec = geo['n_win'], geo['n_dec']
    theta_win = np.empty((n_win, 2*nT))
    theta_all = np.empty((n_dec, 2*nT))
    theta_all[0] = 0.0
    if geo['w_first'] == 0:
        theta_win[0] = 0.0          # window sample 0: the zero initial state
    ring_T = np.zeros(m + 1) if m is not None else None

    def ring_T_read(j: int) -> float:
        if j <= 0:
            return 0.0 if hist is None else float(hist(j*dt)[C])
        return float(ring_T[j % (m + 1)])

    _, dnu0, _ = _plan_signals(plan, 0.0, G, n)
    state = dict(theta=np.zeros(2*nT), g_prev=g_at(0.0, np.zeros(N), dnu0))

    def hook(k, t_k, x, dnu_k, iw, idec):
        x = np.asarray(x)
        if np.iscomplexobj(x):
            x = x.real
        th = state['theta']
        g1 = g_at(t_k, x, dnu_k)
        if scheme == 'cn':
            rhs = th/dt - half_T@th + 0.5*(state['g_prev'] + g1)
        else:
            rhs = th/dt + g1
        if ts_loop is not None and m is not None:
            if scheme == 'cn':
                rhs[0] -= 0.5*ts_loop[2]*(ring_T_read(k - m) + ring_T_read(k + 1 - m))
            else:
                rhs[0] -= ts_loop[2]*ring_T_read(k + 1 - m)
        th = lu_T.solve(rhs)
        if m is not None:
            ring_T[(k + 1) % (m + 1)] = th[nT - 1]
        state['theta'] = th
        state['g_prev'] = g1
        if iw is not None:
            theta_win[iw] = th
        if idec is not None:
            theta_all[idec] = th

    hist_landed = None
    if hist is not None:
        def hist_landed(t):
            return hist(t)[:C]
    extra_landed = None
    if ex is not None:
        def extra_landed(t):
            return ex(t)[:N]
    out = _integrate_landed(td, plan, mode, args, linear=linear, window=window,
                            extra_source=extra_landed, history=hist_landed,
                            started=started, step_hook=hook)
    out['theta'] = theta_win
    out['T_outlet'] = theta_win[:, nT - 1].copy()
    out['theta_all'] = theta_all
    out['record']['feedback'] = _thermal_record(td, aug, plan, linear=linear,
                                                zero=True, forced=False,
                                                chord=None)
    out['record']['wall_time_s'] = time.perf_counter() - started
    return out


def _integrate_feedback(td, aug, plan, mode, args, *, linear, window,
                        extra_source, history, started, forced,
                        step_residuals: bool = False) -> dict:
    """The augmented run (card D8): Crank-Nicolson (backward Euler the
    control), chord-Newton per step unless linear."""
    scheme, dt, t_end, dets = args['scheme'], args['dt'], args['t_end'], \
        args['dets']
    w0, w1, m = args['w0'], args['w1'], args['m']
    G, n, C = td.G, td.n, td.C
    N, nT = aug.n_state, aug.n_nodes
    NZ = N + 2*nT
    nG = n*G
    theta_s = 0.5 if scheme == 'cn' else 1.0
    ex = _extra_full(extra_source, NZ) if extra_source is not None else None
    hist = _history_full(history, C) if history is not None else None
    if td.loop is not None and len(td.loop.rows) != C:
        raise ValueError(f'the loop rows ({len(td.loop.rows)}) must be one '
                         f'per precursor family (C = {C})')
    Mv = aug.M.diagonal()
    # tau = 0 loops: entries of the step matrix (both loops)
    A_s = aug.A
    if m is None and (td.loop is not None or aug.thermal_loop is not None):
        A_s = (A_s + _real_of(aug.loop_matrix(0.0), 'L_a(0)')).tocsc()
    left_base = (sp.diags(Mv/dt, 0, format='csc') + theta_s*A_s).tocsc()
    half = ((1.0 - theta_s)*A_s).tocsc()
    if linear:
        lu = splu(left_base)
        jac = None
    else:
        jac = _JacobianPattern(aug, td)
        jac.bind(left_base, theta_s)
    loop_rows = (np.asarray(td.loop.rows, dtype=np.int64)
                 if td.loop is not None else None)
    coeff = None if td.loop is None else td.loop.coeff
    t_loop = aug.thermal_loop
    ring = np.zeros((m + 1, C)) if m is not None else None
    ring_T = np.zeros(m + 1) if m is not None else None

    def ring_read(j: int):
        if j <= 0:
            if hist is None:
                return np.zeros(C), 0.0
            v = hist(j*dt)
            return v[:C], float(v[C])
        return ring[j % (m + 1)], float(ring_T[j % (m + 1)])

    y0s = _steady_values(td, dets)
    geo = _geometry(dt, t_end, window, w0, w1)
    steps, w_first, w_last = geo['steps'], geo['w_first'], geo['w_last']
    n_win, stride, n_dec = geo['n_win'], geo['stride'], geo['n_dec']
    t_win = np.empty(n_win if n_win else 0, dtype=float)
    y_win = np.empty((n_win, len(dets))) if n_win else np.empty((0, 0))
    theta_win = np.empty((n_win, 2*nT))
    t_all = np.empty(n_dec)
    dx_all = np.empty((n_dec, N))
    theta_all = np.empty((n_dec, 2*nT))
    y_all = np.empty((n_dec, len(dets)))
    if step_residuals:
        # RC-FB (card P3 addendum): per step, filled after each accepted step
        sr_it = np.zeros(steps, dtype=np.int64)
        sr_last = np.empty(steps)
        sr_next = np.empty(steps)

    def f_at(t: float):
        dsa, dnu, q = _plan_signals(plan, t, G, n)
        f = np.empty(NZ)
        f[:N] = _deviation_forcing(td, dsa, dnu, q)
        f[N:] = _thermal_forcing(aug, plan, t, dnu, td.phi0)
        if ex is not None:
            f = f + ex(t)
        return f, dsa, dnu

    x0_inf, th_scale = aug.x0_inf, aug.theta_scale
    f_prev, dsa_prev, dnu_prev = f_at(0.0)
    z = np.zeros(NZ)
    z_old = z
    n_prev = np.zeros(NZ)          # N(z_0, t_0) = 0: dx(0) = 0
    work = np.empty(NZ)
    it_max, it_total, it_max_step = 0, 0, None
    _dec_i = 0
    t_all[0] = 0.0
    dx_all[0] = z[:N]
    theta_all[0] = z[N:]
    if dets:
        y_all[0] = _apply_detectors(td, dets, z[:nG].reshape(G, n), y0s)
    _dec_i = 1
    if w_first == 0:
        # window sample 0 is the initial state at t = 0: zero deviation
        # (REV-1504bc4-01; was left uninitialized)
        t_win[0] = 0.0
        theta_win[0] = z[N:]
        if dets:
            y_win[0] = _apply_detectors(td, dets, z[:nG].reshape(G, n), y0s)
    for k in range(steps):
        t_k = (k + 1)*dt
        f_k, dsa_k, dnu_k = f_at(t_k)
        if scheme == 'cn':
            c = Mv/dt*z - half@z - 0.5*n_prev + 0.5*(f_prev + f_k)
        else:
            c = Mv/dt*z + f_k
        if m is not None:
            infl = np.zeros(NZ)
            d_prev, T_prev = ring_read(k - m)
            d_next, T_next = ring_read(k + 1 - m)
            if scheme == 'cn':
                if loop_rows is not None:
                    infl[loop_rows] = coeff*(d_prev + d_next)
                if t_loop is not None:
                    infl[N] = t_loop[2]*(T_prev + T_next)
                c = c - 0.5*infl
            else:
                if loop_rows is not None:
                    infl[loop_rows] = coeff*d_next
                if t_loop is not None:
                    infl[N] = t_loop[2]*T_next
                c = c - infl
        if linear:
            z_new = lu.solve(c)
            n_new = n_prev
        else:
            z_pred = (2.0*z - z_old) if k > 0 else z.copy()
            J = jac.step_matrix(z_pred, dsa_k, dnu_k)
            lu = splu(J)
            zi = z_pred
            s_prev = math.inf
            converged = False
            s = math.inf
            for it in range(1, _CHORD_MAX + 1):
                R = (Mv/dt*zi + theta_s*(A_s@zi
                                         + jac.bilinear(zi, dsa_k, dnu_k, work))
                     - c)
                d = -lu.solve(R)
                zi = zi + d
                s = max(float(np.abs(d[:N]).max())/x0_inf,
                        float(np.abs(d[N:]).max())/th_scale)
                if not math.isfinite(s):
                    break
                if s <= _CHORD_TOL or (s <= _CHORD_FLOOR and s > 0.5*s_prev):
                    converged = True
                    break
                s_prev = s
            if not converged:
                raise ValueError(f'the chord-Newton iteration did not converge at '
                                 f'step {k + 1} (t = {t_k!r} s) within '
                                 f'{_CHORD_MAX} iterations: last scaled increment '
                                 f'{s!r} (card D8: <= {_CHORD_TOL:g}, or <= '
                                 f'{_CHORD_FLOOR:g} at the roundoff floor)')
            if it > it_max:
                it_max, it_max_step = it, k + 1
            it_total += it
            z_new = zi
            n_new = jac.bilinear(z_new, dsa_k, dnu_k, np.empty(NZ))
            if step_residuals:
                # RC-FB: the step residual once more at the accepted iterate,
                # the step's c and chord factors (one extra solve)
                R_acc = (Mv/dt*z_new + theta_s*(A_s@z_new
                                                + jac.bilinear(z_new, dsa_k, dnu_k,
                                                               np.empty(NZ)))
                         - c)
                d_acc = -lu.solve(R_acc)
                sr_it[k] = it
                sr_last[k] = s
                sr_next[k] = max(float(np.abs(d_acc[:N]).max())/x0_inf,
                                 float(np.abs(d_acc[N:]).max())/th_scale)
        if not np.all(np.isfinite(z_new)):
            raise FloatingPointError(f'non-finite state at step {k + 1} '
                                     f'(t = {t_k!r} s)')
        z_old, z = z, z_new
        n_prev = n_new
        if m is not None:
            if C:
                ring[(k + 1) % (m + 1)] = z[nG:N].reshape(C, n)[:, n - 1]
            ring_T[(k + 1) % (m + 1)] = z[N + nT - 1]
        f_prev, dsa_prev, dnu_prev = f_k, dsa_k, dnu_k
        if w_first is not None and w_first <= k + 1 <= w_last:
            iw = k + 1 - w_first
            t_win[iw] = t_k
            theta_win[iw] = z[N:]
            if dets:
                y_win[iw] = _apply_detectors(td, dets, z[:nG].reshape(G, n), y0s)
        if (k + 1) % stride == 0 and _dec_i < n_dec:
            t_all[_dec_i] = t_k
            dx_all[_dec_i] = z[:N]
            theta_all[_dec_i] = z[N:]
            if dets:
                y_all[_dec_i] = _apply_detectors(td, dets, z[:nG].reshape(G, n),
                                                 y0s)
            _dec_i += 1
    wall = time.perf_counter() - started
    chord = (None if linear else dict(iterations_max=int(it_max),
                                      iterations_max_step=it_max_step,
                                      iterations_total=int(it_total),
                                      steps=int(steps), limit=_CHORD_MAX))
    t_s = None
    if plan.omega is not None:
        try:
            t_s = settle_time(td, plan.omega, feedback=aug.feedback,
                              _force_augmented=forced)
        except ValueError:
            t_s = None
    record = dict(
        inputs=dict(mode=mode.describe(),
                    forcing=(plan.sinusoid.describe() if plan.sinusoid
                             is not None else dict(
                                 kind='law', law=getattr(plan.law, 'record',
                                                         None))),
                    dt=dt, t_end=t_end, scheme=scheme, linear=bool(linear),
                    window=(None if window is None else [w0, w1]),
                    extra_source=extra_source is not None,
                    history=history is not None),
        base=td.base, k_fv=td.k_fv, scheme=scheme,
        N=(None if plan.omega is None
           else int(round(2.0*math.pi/plan.omega/dt))),
        dt=dt, m=m, t_s=t_s,
        window=(None if window is None else [float(w0), float(w1)]),
        steps=steps, wall_time_s=wall,
        flags=(None if plan.omega is None else _flags_at(td, plan.omega)),
        environment=environment(),
        feedback=_thermal_record(td, aug, plan, linear=linear, zero=False,
                                 forced=forced, chord=chord))
    out = dict(t=t_win, y=y_win, t_all=t_all, dx_all=dx_all, y_all=y_all,
               y0=y0s, m=m, dt=dt, steps=steps,
               phase_start=(plan.start if plan.sinusoid is not None else None),
               theta=theta_win, T_outlet=theta_win[:, nT - 1].copy(),
               theta_all=theta_all, record=record)
    if step_residuals:
        out['step_residuals'] = dict(iterations=sr_it, s_last=sr_last,
                                     s_next=sr_next)
    return out


# ---------------------------------------------------------------------------
# D8: the gain fit
# ---------------------------------------------------------------------------

def _leg_t(t: np.ndarray, omega: float, start: str, tau: np.ndarray) \
        -> np.ndarray:
    """The design matrix [cos(omega t), sin(omega t), P_0..P_3(tau)]
    (card D8); tau the linear map to [-1, 1] over the window."""
    cols = [np.cos(omega*t), np.sin(omega*t)]
    from scipy.special import eval_legendre
    for p in range(4):
        cols.append(eval_legendre(p, tau))
    return np.stack(cols, axis=1)


def fit_gain(t, y, omega, amplitude, start: str = 'cos', *,
             step: float | None = None) -> dict:
    """The gain fit of record (card D8, adapted from WP2's C9).

    Least squares (``numpy.linalg.lstsq(..., rcond=None)``) of the detector
    output ``y`` (Tw,) for one detector or (Tw, D) for several on
    ``[cos(omega t), sin(omega t), P_0..P_3(tau)]``, tau linear from -1 at
    the first window sample to +1 at the last. With a and b the cosine and
    sine coefficients, ``Y = a - i b`` and ``K = Y/A`` for a cosine start,
    ``K = (b + i a)/A`` for a sine start. Returns ``K`` (D, complex),
    ``a`` and ``b``, the trend coefficients ``c`` (4, D), the residual rms
    over the window normalized by max |Y|, and the settle indicator
    ``|K_1 - K_2|/|K|`` of the same fit on the window's two halves (D,)
    (``nan`` when a half has fewer than 8 samples). The amplitude A is
    finite and nonzero (ValueError otherwise: a zero amplitude has no gain).

    step (keyword-only; card TASK-20261027-03 P3, D8): the step size dt in
    s; when given the basis gains one column ``(-1)^k``, ``k = rint(t/dt)``
    the step index (Crank-Nicolson's undamped stiff mode; owner ruling of
    2026-10-27 for TASK-20261025-03 I-1), the halves' fits too, and the
    result its coefficient ``alternating`` (D,). Every window sample lies
    on the step grid within 1e-6 of a step (ValueError otherwise). None
    (the default): the landed fit, unchanged.
    """
    w = _positive_omega(omega, 'fit_gain')
    amp = float(amplitude)
    if not math.isfinite(amp) or amp == 0.0:
        raise ValueError(f'fit_gain: amplitude must be finite and nonzero '
                         f'(a zero amplitude has no gain), got {amplitude!r}')
    if start not in ('cos', 'sin'):
        raise ValueError(f"start must be 'cos' or 'sin', got {start!r}")
    t = np.asarray(t, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    if t.size < 8:
        raise ValueError(f'fit_gain needs at least 8 window samples, '
                         f'got {t.size}')
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[0] != t.size:
        raise ValueError(f'y must be a (Tw,) or (Tw, D) array over the '
                         f'{t.size} sample times, got shape {y.shape!r}')
    tau = 2.0*(t - t[0])/(t[-1] - t[0]) - 1.0 if t.size > 1 \
        else np.zeros(t.size)
    A = _leg_t(t, w, start, tau)
    if step is not None:
        st_ = float(step)
        if not (math.isfinite(st_) and st_ > 0):
            raise ValueError(f'fit_gain: step must be finite and > 0 (s), '
                             f'got {step!r}')
        kk = np.rint(t/st_)
        if np.any(np.abs(t/st_ - kk) > _ALT_STEP_RTOL):
            raise ValueError('fit_gain: the (-1)^k column needs every sample '
                             'time on the step grid (|t/dt - k| <= 1e-6)')
        A = np.concatenate([A, np.where(np.mod(kk, 2.0) == 0.0, 1.0,
                                        -1.0)[:, None]], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a = coef[0].copy()
    b = coef[1].copy()
    Y = a - 1j*b
    if start == 'cos':
        K = Y/amp
        K_num = Y
    else:
        K = (b + 1j*a)/amp
        K_num = b + 1j*a
    c = coef[2:6].copy()
    resid = y - A@coef
    scale = max(1e-300, np.abs(K_num).max())
    residual_rms = float(np.sqrt(np.mean(resid**2))/scale)
    settle = np.empty(y.shape[1])
    mid = t.size//2
    if min(mid, t.size - mid) >= 8:
        # both halves admit the fit; below that the indicator is nan, not
        # an error (recursion must give up, not refuse: a larger window
        # halves until its halves are too small)
        if step is None:
            k1 = fit_gain(t[:mid], y[:mid], w, 1.0, start)
            k2 = fit_gain(t[mid:], y[mid:], w, 1.0, start)
        else:
            k1 = fit_gain(t[:mid], y[:mid], w, 1.0, start, step=step)
            k2 = fit_gain(t[mid:], y[mid:], w, 1.0, start, step=step)
        settle = np.abs(k1['K'] - k2['K'])/np.maximum(
            np.abs(K_num), 1e-300)
    else:
        settle[:] = np.nan
    out = dict(K=K, Y=Y, a=a, b=b, c=c, residual_rms=residual_rms,
               settle_indicator=settle)
    if step is not None:
        out['alternating'] = coef[6].copy()
    return out


# ---------------------------------------------------------------------------
# D9: the discrete (warped) kernel of Crank-Nicolson
# ---------------------------------------------------------------------------

def _forcing_vector(td: TimeDomainSystem, mode: Mode, omega: float) \
        -> np.ndarray:
    """The full-state forcing per unit amplitude B(omega) (card D9), the
    ``Term.forcing`` sum as a flat complex vector in the block layout."""
    b_n, b_C = mode.forcing(td.noise_system, omega)
    b_C = np.zeros((td.C, td.n)) if b_C is None else np.asarray(b_C)
    return np.concatenate([np.asarray(b_n, dtype=complex).ravel(),
                           np.asarray(b_C, dtype=complex).ravel()])


def discrete_kernel(td: TimeDomainSystem, mode: Mode, detectors: object,
                    omega: float, dt: float, *, feedback: object = None,
                    _force_augmented: bool = False) -> dict:
    """The discrete kernel of the linearized Crank-Nicolson step (card D9):
    a sinusoid sampled at the step times, ``tau = m dt`` on a delayed loop.

    ``K_disc = Dets [A0 + i omega' M + L(omega)]^{-1} B(omega)`` per unit
    mode amplitude, with the warped core frequency
    ``omega' = (2/dt) tan(omega dt/2)`` and the loop entries at the true
    omega (the delay is ``exp(-i omega tau)`` exactly). Without a loop this
    is ``noise_sim.kernel`` at omega' (up to its own critical sigma_a and
    detector conventions). Returns ``K`` (D, complex), ``omega_warped``, and
    a record.

    feedback (keyword-only, or the system's own model; card TASK-20261027-03
    P3, D8): ``[A_a + i omega' M_a + L_a(omega)] z = (b_m(omega),
    b_T,m(omega))`` on the augmented system (both loops at the true omega;
    the right side of ``feedback.augmented_block``), one splu and one step
    of fixed-precision refinement on the same factors (feedback's route A);
    mode may be a ``feedback.InletTemperatureMode``. Added keys: ``theta``
    (2 n_T,) complex and ``K_T_outlet`` (the last salt node), K per unit
    mode amplitude. With every reactivity coefficient exactly 0.0, ``K`` is
    the landed one bit for bit and the temperatures solve the warped
    thermal rows alone (``_force_augmented=True``, a test hook, solves the
    augmented block anyway).

    mode may be a :class:`VelocityMode` (card TASK-20261025-03 P4a): ``B`` of
    :func:`velocity_source` at the true omega (``k = omega/u`` for
    ``'advected'``), its refusals (per-cell, stagnant, feedback), and
    ``record['velocity']``.
    """
    _started = time.perf_counter()
    _refuse_attributed(mode)            # card TASK-20261211-02 DV2
    w = _positive_omega(omega, 'discrete_kernel')
    dtf = float(dt)
    if not (math.isfinite(dtf) and dtf > 0):
        raise ValueError(f'discrete_kernel: dt must be finite and positive, '
                         f'got {dt!r}')
    dets = _check_detectors(detectors, td)
    fb = _resolve_feedback(td, feedback)
    vel = None
    if isinstance(mode, VelocityMode):
        _velocity_refusals(td, fb)                 # card D-P4.2
        vel = velocity_source(td, mode, w)
    if fb is None and _is_inlet(mode):
        raise ValueError('an inlet-temperature mode needs a feedback model: '
                         'pass feedback=... (keyword) or build the system with '
                         'from_noise_system(..., feedback=...)')
    if fb is not None and _is_inlet(mode) and td.noise_system.kind != 'flowing':
        raise ValueError('an inlet-temperature mode needs a flowing system: a '
                         'stagnant system has no inlet (card R-1)')
    m = _delay_index(td, dtf)
    wp = (2.0/dtf)*math.tan(w*dtf/2.0)
    left = (td.A0 + td.loop_matrix(w)
            + 1j*wp*sp.diags(td.M.diagonal(), 0, format='csc')).tocsc()
    nG = td.n*td.G
    y0s = _steady_values(td, dets)
    extra = {}
    if fb is None or (_fbm_zero(td, fb) and not _force_augmented):
        if vel is not None:
            b = vel['B']                           # card D-P4.1
        elif td.cells is not None or isinstance(mode, CellMode):
            b = _cell_forcing_vector(td, mode)     # card D-P3.2 (refusals too)
        else:
            b = (np.zeros(td.n_state, dtype=complex) if _is_inlet(mode)
                 else _forcing_vector(td, mode, w))
        x = _lu_solve(splu(left), b)
        if fb is not None:
            aug = _augmented_of(td, fb)
            st = aug.setup
            Td = _fbm._thermal_matrix(st, wp, loop_omega=w)
            _, bT = _fbm._rhs(st, mode, w)
            rhs = bT - st['coupling']@np.asarray(x, dtype=complex)
            th = splu(sp.csc_matrix(Td)).solve(rhs)
            extra = dict(theta=th, K_T_outlet=complex(th[aug.n_nodes - 1]))
    else:
        aug = _augmented_of(td, fb)
        st = aug.setup
        Td = _fbm._thermal_matrix(st, wp, loop_omega=w)
        Z = sp.bmat([[left, sp.csc_matrix(st['B_T'], dtype=complex)],
                     [sp.csc_matrix(st['coupling'], dtype=complex), Td]],
                    format='csc')
        b, bT = _fbm._rhs(st, mode, w)
        r = np.concatenate([b, bT])
        lu = splu(Z)
        z = lu.solve(r)
        z = z + lu.solve(r - Z@z)              # one refinement step, same factors
        x = z[:aug.n_state]
        th = z[aug.n_state:]
        extra = dict(theta=th, K_T_outlet=complex(th[aug.n_nodes - 1]))
    K = _apply_detectors(td, dets, x[:nG].reshape(td.G, td.n), y0s) \
        if dets else np.zeros(0, dtype=float)
    record = dict(inputs=dict(omega_rad_s=w, dt=dtf, mode=mode.describe()),
                  base=td.base, k_fv=td.k_fv, scheme='cn', N=None,
                  dt=dtf, m=m, t_s=None, window=None, steps=0,
                  wall_time_s=time.perf_counter() - _started,
                  flags=_flags_at(td, w), environment=environment())
    if vel is not None:
        record['velocity'] = dict(vel['record'])
    if fb is not None:
        aug = _augmented_of(td, fb)
        zero = aug.is_zero and not _force_augmented
        tres = _fbm.thermal_omega_res(td.noise_system, fb)
        record['feedback'] = dict(
            augmented=aug.describe(), zero_short_circuit=bool(zero),
            forced_augmented=bool(_force_augmented),
            solve=('the landed neutron kernel; the warped thermal rows alone'
                   if zero else 'one splu of [A_a + i omega\' M_a + L_a(omega)] '
                   'and one refinement step on the same factors'),
            thermal_omega_res=tres,
            thermal_above_omega_res=(None if tres is None
                                     else bool(w > tres['omega_T_rad_s'])))
    return dict(K=K.astype(complex), omega_warped=wp, dt=dtf, m=m,
                record=record, **extra)


def _fbm_zero(td: TimeDomainSystem, fb) -> bool:
    return _augmented_of(td, fb).is_zero


# ---------------------------------------------------------------------------
# D11: gain -- step, settle, window, run, fit (the rule of record)
# ---------------------------------------------------------------------------

def gain(td: TimeDomainSystem, mode: Mode, detectors: object, omega: float,
         amplitude: float, *, N: int = 256, linear: bool = False,
         start: str = 'cos', scheme: str = 'cn', feedback: object = None,
         _force_augmented: bool = False, _step_residuals: bool = False) -> dict:
    """The gain of one mode on one detector set at omega (card D7, D8, D11):
    ``dt = step_size(td, omega, N)``, ``t_s = settle_time(td, omega)``, the
    window ``[t_s, t_s + 10 T]``, one :func:`integrate` run and one
    :func:`fit_gain` fit. Returns ``K``, ``c``, ``residual_rms``,
    ``settle_indicator``, ``dt``, ``m``, ``t_s``, ``window``, the window
    samples ``t`` and ``y``, and the record. ``linear=True`` runs the
    linearized system (amplitude-free); ``linear=False`` the bilinear
    (multiplicative) one. ``amplitude`` is finite and nonzero (ValueError
    otherwise; the unperturbed run A = 0 is :func:`integrate`'s).

    feedback (keyword-only, or the system's own model; card TASK-20261027-03
    P3, D8): the settle time of :func:`settle_time` with the model
    (``max(10 T, 20 T_c, 10 T_th)``), the run with feedback and the fit with
    one ``(-1)^k`` column (``fit_gain(..., step=dt)``); mode may be a
    ``feedback.InletTemperatureMode``. Added keys: ``K_T_outlet`` (the
    outlet salt temperature's gain, K per unit amplitude, the same fit),
    ``alternating`` (D,) (the column's coefficients), ``T_outlet`` and
    ``theta`` (the window samples). With every reactivity coefficient
    exactly 0.0 the settle rule, window, run and fit are the landed ones
    (``K`` bit for bit), and ``K_T_outlet`` is fitted on that window.

    _step_residuals (private, keyword-only; card TASK-20261027-03 P3
    addendum, RC-FB): forwarded to the run as ``_force_augmented`` is; True
    adds the run's ``step_residuals`` (see :func:`integrate`), refused
    (ValueError) off the augmented nonlinear path.

    mode may be a :class:`VelocityMode` (card TASK-20261025-03 P4a) with
    ``linear=True`` (D-P4.2; the default ``linear=False`` is refused except
    for the circuit-wide change below): the landed rule of record, the run of
    :func:`integrate` and the fit of ``gain``, without the (-1)^k column (the
    landed one; ``fit_gain(..., step=dt)`` on the returned window samples
    adds it); ``record['velocity']`` as the run's. The circuit-wide
    flow-rate change
    (``VelocityMode(0.0, loop_transit='modulated')``, card P4b) with
    ``linear=False`` runs on the fluid clock (:func:`integrate` with ``N=``,
    ``ds = step_size(td, omega, N)``; amplitude du in cm/s, ``|du/u0| < 1``):
    the landed settle time and window ``[t_s, t_s + 10 T]`` in t, the landed
    fit on the non-uniform step times; ``dt`` is ds, and ``record['clock']``
    gives ds, m, a, min and max dt and the realized loop times."""
    w = _positive_omega(omega, 'gain')
    if not math.isfinite(float(amplitude)) or float(amplitude) == 0.0:
        raise ValueError(f'gain: amplitude must be finite and nonzero (a zero '
                         f'amplitude has no gain; integrate runs the '
                         f'unperturbed system), got {amplitude!r}')
    Nn = _check_N(N, 'N')
    scheme = _check_scheme(scheme)
    if start not in ('cos', 'sin'):
        raise ValueError(f"start must be 'cos' or 'sin', got {start!r}")
    dets = _check_detectors(detectors, td)
    fb = _resolve_feedback(td, feedback)
    flow = False
    if isinstance(mode, VelocityMode):
        _velocity_refusals(td, fb, linear=linear, mode=mode)   # card D-P4.2
        flow = _is_flow_run(mode, linear)                      # card P4b
    if fb is None and _is_inlet(mode):
        raise ValueError('an inlet-temperature mode needs a feedback model: '
                         'pass feedback=... (keyword) or build the system with '
                         'from_noise_system(..., feedback=...)')
    if not isinstance(_step_residuals, (bool, np.bool_)):
        raise ValueError(f'_step_residuals must be a bool, got {_step_residuals!r}')
    if _step_residuals:
        if fb is None:
            _refuse_step_residuals('feedback=None (the landed solver)')
        if _fbm_zero(td, fb) and not _force_augmented:
            _refuse_step_residuals('the zero short-circuit (every reactivity '
                                   'coefficient 0.0, no _force_augmented)')
        if linear:
            _refuse_step_residuals('linear=True (one factorization, no chord '
                                   'iteration)')
    dt = step_size(td, w, Nn)
    if fb is None:
        t_s = settle_time(td, w)
    else:
        t_s = settle_time(td, w, feedback=fb, _force_augmented=_force_augmented)
    T = 2.0*math.pi/w
    t_end = t_s + _WINDOW_PERIODS*T
    if flow:
        # card TASK-20261025-03 P4b (D-P4.3, D-P4.4): the fluid clock with N,
        # ds = step_size(td, omega, N) = dt above; the window [t_s, t_end]
        run = integrate(td, mode, Sinusoid(w, amplitude, start), N=Nn,
                        t_end=t_end, scheme=scheme, linear=False,
                        detectors=dets, window=(t_s, t_end))
    elif fb is None:
        run = integrate(td, mode, Sinusoid(w, amplitude, start), dt=dt,
                        t_end=t_end, scheme=scheme, linear=linear,
                        detectors=dets, window=(t_s, t_end))
    elif _step_residuals:
        run = integrate(td, mode, Sinusoid(w, amplitude, start), dt=dt,
                        t_end=t_end, scheme=scheme, linear=linear,
                        detectors=dets, window=(t_s, t_end), feedback=fb,
                        _force_augmented=_force_augmented, _step_residuals=True)
    else:
        run = integrate(td, mode, Sinusoid(w, amplitude, start), dt=dt,
                        t_end=t_end, scheme=scheme, linear=linear,
                        detectors=dets, window=(t_s, t_end), feedback=fb,
                        _force_augmented=_force_augmented)
    zero = fb is not None and _fbm_zero(td, fb) and not _force_augmented
    step = None if (fb is None or zero) else dt
    if step is None:
        fit = fit_gain(run['t'], run['y'], w, amplitude, start)
    else:
        fit = fit_gain(run['t'], run['y'], w, amplitude, start, step=step)
    record = dict(run['record'])
    record.pop('inputs', None)
    record['inputs'] = dict(
        mode=mode.describe(),
        forcing=dict(kind='sinusoid', omega_rad_s=w,
                     amplitude=float(amplitude), start=start),
        base=td.base, k_fv=td.k_fv, scheme=scheme, N=Nn, dt=dt, m=run['m'],
        t_s=t_s, window=[t_s, t_end], linear=bool(linear),
        detectors=[d.describe() for d in dets],
        flags=record.get('flags'), environment=record.get('environment'))
    record['fit'] = dict(residual_rms=fit['residual_rms'],
                         c=[list(v) for v in fit['c']],
                         start=start)
    out = dict(K=fit['K'], c=fit['c'], residual_rms=fit['residual_rms'],
               settle_indicator=fit['settle_indicator'], dt=dt, m=run['m'],
               t_s=t_s, window=(t_s, t_end), steps=run['steps'],
               t=run['t'], y=run['y'], record=record)
    if fb is not None:
        fit_T = fit_gain(run['t'], run['T_outlet'], w, amplitude, start,
                         step=step)
        out.update(K_T_outlet=complex(fit_T['K'][0]),
                   T_outlet=run['T_outlet'], theta=run['theta'])
        if step is not None:
            out['alternating'] = fit['alternating']
        record['fit'].update(alternating_column=step is not None,
                             T_outlet=dict(residual_rms=fit_T['residual_rms'],
                                           settle_indicator=float(
                                               fit_T['settle_indicator'][0])))
        record['settle_rule'] = ('max(10 T, 20 T_c)' if zero else
                                 'max(10 T, 20 T_c, 10 T_th)')
    if _step_residuals:
        out['step_residuals'] = run['step_residuals']
    return out
