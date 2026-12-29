"""The finite-volume noise system at its own critical state (opt-in).

A flowing ``noise_sim.NoiseSystem`` (``noise_sim.flowing_system``) carries
the critical sigma_a and phi0 of the continuous model
(``flowing.static_reference_cell_averages``). Its finite-volume (FV) block
with that sigma_a is not singular at omega = 0: it is off its own
criticality by k_FV - 1, which is first order in the cell width.

Derivation. The steady block is A(f) = A0 + f B, with f multiplying every
nu_sigma_f (prompt births and precursor production); A(1/k_FV) is singular.
Let x_p and x_o solve A_p x = b with A_p = A(1), and A_o x = b with A_o =
A(1/k_FV), both at omega. Then x_p - x_o = A_p^-1 (1/k_FV - 1) B x_o, and
near criticality x_o is close to c x0, x0 the fundamental mode. Since -B x0
is the forcing of a uniform relative fission perturbation of every group,
the relative error of x_p is (k_FV - 1) H(omega) to first order, H the
relative FLUX response to that perturbation: delta phi over phi0, both
weighted with nu_sigma_f. The relative power response is G = 1 + H in an
open loop, 1 the direct term of the perturbed nu_sigma_f.

In a closed loop the power also has the direct term of the feedback, and
the feedback forcing scales with nu_sigma_f as well. With one mode, D the
inverse of the open-loop H, and K(omega) the feedback's relative loss of
production per unit dP/P0 (K = K_fb at omega = 0),

  H = 1/(D (1 + K) + K),  G = (1 + D) H,  H = (1 + K) G - 1,

and the relative error is again (k_FV - 1) H, with H the closed-loop flux
response. H is not G - 1 there: at zero frequency H = G = 1/K_fb.

What the relative error is for (one mode, first order):
  the flux relative to phi0, or the power relative to P0, for an absorption
  perturbation, and the flux in absolute units for a source given in absolute
  units: (k_FV - 1) H;
  the power for a fission perturbation, G itself: (k_FV - 1) H as well,
  since the forcing grows with nu_sigma_f while the direct term does not;
  the flux for a fission perturbation, the forcing alone, and the flux
  relative to phi0 for a source given in absolute units (a source mode of
  noise_sim): (k_FV - 1) (H + 1);
  the flux of a cross-section perturbation in absolute units, with each state
  at unit production: k_FV - 1 less than the same flux relative to phi0.
These differ from the estimate by at most |k_FV - 1|.

G grows as 1/omega in an open loop at criticality, and tends to 1/K_fb in a
closed loop at the own state (K_fb the power coefficient per unit dP/P0).
For the system as given 1/(K_fb - (k_FV - 1)) is the zero-frequency value of
G in the fundamental-mode approximation, whatever the number of thermal
nodes; with one node the exact one is 1/(K_fb + 1/G_open(0)), and the two
part where K_fb is close to k_FV - 1.

``own_critical_system(system)`` returns the same system at its own critical
state: nu_sigma_f / k_FV and the FV mode of
``surrogate.lambda_mode(refine=1)``, accepted by the rule of
``noise_sim.cell_system``. Every consumer of a NoiseSystem takes it
unchanged (``noise_sim.kernel``, ``feedback.kernel``). Which state a system
holds is not stored on it: a driver stores ``critical_record(system)``
beside its results. ``critical_offset`` estimates what the offset does to a
response of the system as given. In the package only ``run_noise`` uses this
module, for a case with ``critical_state: own``; no default changes.

Exact routes. ``noise_field.exact_propagating_csd`` and
``exact_local_white_csd`` compare with the continuous model linearized
about its own critical state. They refuse a system whose sigma_a is off that
state by more than a relative bracket of 1e-5, and one whose phi0 differs
from it in shape by more than ``noise_field.PHI0_SHAPE_RTOL`` = 1e-12. A
system returned here is off by about k_FV - 1, so one of the two refuses it
unless k_FV - 1 is below the bracket and the FV mode has the shape of the
continuous one, as on a mesh of one cell, where any two fluxes of a group are
proportional. They do not test which state a system holds: do not hand them
one from here.

The own state is not more accurate everywhere. It removes the 1/omega
growth of the error; a first-order error remains, that of the upwind
precursors among it. From 0.25 to 0.5 rad/s up (it depends on the loop) the
state of the continuous model is the more accurate one at most frequencies,
with an open inlet as well as with a loop, and on fine meshes as well as on
coarse ones: on seven slabs of 512 cells, from there up to 32 rad/s, at 79
to 100 % of the frequencies and by up to a factor of 23. Near 1 rad/s both errors
are first order. At 32 rad/s the error of the continuous model's state is
second order with zero-flux faces and below 2e-5 with reflecting ones.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.sparse.linalg import splu

from . import feedback as feedback_mod
from . import flowing, noise_sim, spectra, surrogate

# critical_record: |k_FV - 1| of a system at its own state (roundoff of the
# eigenvalue; the tolerance to which lambda_mode confirms k_FV by its adjoint)
OWN_STATE_RTOL = 1e-10
OFFSET_DEFINITION = (
    'estimate = |(k_FV - 1) H(omega)|, H = the relative flux response (delta phi over phi0, both '
    'weighted with nu_sigma_f; closed loop: with the feedback) per unit uniform relative '
    'perturbation of nu_sigma_f in every group: the relative difference between the response of '
    'the system as given and that at its own critical state. In an open loop H = G - 1, G = dP/P0 '
    'of the same perturbation (`gain`, direct term included)')


def _require_flowing(system, what: str) -> None:
    if isinstance(system, noise_sim.CellSystem):
        raise ValueError(f'{what}: a per-cell system (noise_sim.CellSystem) is refused: '
                         'cell_system already builds it at its own finite-volume critical '
                         'state')
    if not isinstance(system, noise_sim.NoiseSystem):
        raise ValueError(f'{what}: system must be a flowing msrnoise.noise_sim.NoiseSystem, '
                         f'got {type(system).__name__}')
    if system.kind != 'flowing':
        raise ValueError(f'{what}: a {system.kind} system is refused: its uniform reflecting '
                         'state is exact on every mesh, so there is no offset to remove')


def _at_unit_production(system: noise_sim.NoiseSystem, what: str) -> noise_sim.NoiseSystem:
    """The system with phi0 times the power of two (exact) that brings its
    production, integral nu_sigma_f phi0 dx, nearest to 1. The rows of a
    closed-loop solve hold phi0 beside entries that do not scale with it, so
    that far from unit production its factorization loses the answer. A
    state at unit production (noise_sim.flowing_system, own_critical_system)
    has the exponent 0 and is returned as it is, bit for bit. ValueError
    unless phi0 is positive in every group and cell: zero or a reversed sign
    is no critical state."""
    if not np.all(system.phi0 > 0):
        raise ValueError(f'{what}: phi0 must be positive in every group and cell, its smallest '
                         f'value is {float(system.phi0.min())!r}')
    top = int(np.frexp(system.phi0.max())[1])      # first by the maximum: no overflow in the sum
    production = float(np.sum(system.group_values('nu_sigma_f')[:, None]*np.ldexp(system.phi0, -top)
                              * np.asarray(system.mesh.cell_widths, dtype=float)[None, :]))
    if not production > 0:                         # no fission: lambda_mode refuses it by name
        return system
    shift = top+int(np.rint(np.log2(production)))
    return system if shift == 0 else replace(system, phi0=np.ldexp(system.phi0, -shift))


def _lambda_state(system: noise_sim.NoiseSystem) -> surrogate.StaticState:
    """surrogate.lambda_mode(refine=1) of the system as given. The per-group
    coefficients go in per cell, (G, n), so that G = n is not ambiguous."""
    p, n = flowing._group_arrays(system.medium), system.n
    cells = [np.repeat(p[key][:, None], n, axis=1)
             for key in ('D', 'v', 'sigma_a', 'nu_sigma_f')]
    return surrogate.lambda_mode(
        system.mesh, *cells, list(system.precursors), u=p['u'],
        scatter=p['scatter'] if np.any(p['scatter']) else None,
        chi_prompt=p['chi_prompt'], groups=system.G, left=system.faces[0],
        right=system.faces[1], loop_time_s=system.loop_time_s,
        return_fraction=system.return_fraction, refine=1)


def _acceptance(system: noise_sim.NoiseSystem, C0=None) -> dict:
    """The criticality rule of noise_sim.cell_system on the system's own
    steady block (flowing.coupled_block at omega = 0, the block of its noise
    solves): the ratio ||A x0|| / ||F x0|| <= CELL_CRIT_RTOL or the
    componentwise backward error <= CELL_BACKWARD_RTOL, x0 = (phi0, C0).
    C0 None: the steady precursors of phi0, from the block's own precursor
    rows. arm: 'both', 'ratio', 'backward_error', or None (not critical)."""
    G, n = system.G, system.n
    A = flowing.coupled_block(system.mesh, system.medium, system.precursors, 0.0,
                              system.loop_time_s, system.return_fraction,
                              left=system.faces[0], right=system.faces[1]).tocsc().real
    phi = system.phi0.ravel()
    if C0 is None:
        nG = G*n
        C0 = (splu(A[nG:, nG:].tocsc()).solve(-(A[nG:, :nG]@phi)) if system.C
              else np.zeros(0))
    p = flowing._group_arrays(system.medium)
    betas, _ = flowing._precursor_arrays(system.precursors, G)
    B = surrogate._fission_block(n, G, np.repeat(p['nu_sigma_f'][:, None], n, axis=1),
                                 flowing._chi_prompt_cells(p['chi_prompt'], G, n), betas)
    ratio, cw = surrogate._critical_measures(A, B, 1.0,
                                             np.concatenate([phi, np.asarray(C0).ravel()]))
    by_ratio = ratio <= noise_sim.CELL_CRIT_RTOL
    by_cw = cw <= noise_sim.CELL_BACKWARD_RTOL
    arm = ('both' if by_ratio and by_cw else 'ratio' if by_ratio
           else 'backward_error' if by_cw else None)
    return dict(ratio=ratio, backward_error=cw, arm=arm)


def own_critical_system(system: noise_sim.NoiseSystem) -> noise_sim.NoiseSystem:
    """The flowing system at the critical state of its own FV block: a new
    NoiseSystem with nu_sigma_f / k_FV in a new medium dict (sigma_a and
    every other entry as given) and phi0 the FV fundamental mode at unit
    production of the critical system (noise_sim.PHI0_NORMALIZATION),
    whatever the scale of the given phi0. Mesh, precursors, faces, loop,
    return fraction, verified band, name and steady are the given system's;
    `steady` then names the path of the state it was built from. The given
    system and its arrays are not written.

    ValueError: a stagnant system, a CellSystem or any other type; a
    refusal of surrogate.lambda_mode; a state that passes neither measure of
    noise_sim.cell_system (CELL_CRIT_RTOL, CELL_BACKWARD_RTOL) on the
    returned system's own block. A system already at its own state returns
    an equal one to roundoff."""
    _require_flowing(system, 'own_critical_system')
    state = _lambda_state(system)
    given = system.medium['nu_sigma_f']
    nsf = np.asarray(given, dtype=float)/float(state.k)
    out = replace(system, medium=dict(system.medium, nu_sigma_f=(nsf if nsf.ndim
                                                                 else float(nsf))),
                  phi0=np.array(state.phi0, dtype=float))
    acc = _acceptance(out, state.C0)
    if acc['arm'] is None:
        raise ValueError(
            'own_critical_system: the state is not critical for its finite-volume block: '
            f'||A(0) x0|| / ||F x0|| = {acc["ratio"]:.3e} > {noise_sim.CELL_CRIT_RTOL:g} and '
            f'the componentwise backward error {acc["backward_error"]:.3e} > '
            f'{noise_sim.CELL_BACKWARD_RTOL:g}')
    return out


def critical_record(system: noise_sim.NoiseSystem) -> dict:
    """Which critical state a flowing system holds, as JSON data for a driver
    to store beside its results: k_fv and k_fv_minus_1 (a fresh
    surrogate.lambda_mode(refine=1) of the system as given),
    critical_ratio, backward_error_componentwise (the measures of
    noise_sim.cell_system for the phi0 the system holds, its precursors
    from the block's own rows) with their bounds and critical_arm ('both',
    'ratio', 'backward_error' or None: neither passes), at_own_state (an arm
    passes and |k_FV - 1| <= OWN_STATE_RTOL; the second condition because
    the backward-error arm loses its power as D/dx^2 grows), state (one
    sentence), mesh, faces, loop_time_s and return_fraction. The scale of
    phi0 does not matter (_at_unit_production). ValueError: a stagnant system, a CellSystem or
    any other type, a phi0 that is not positive in every group and cell, and
    a refusal of surrogate.lambda_mode."""
    _require_flowing(system, 'critical_record')
    system = _at_unit_production(system, 'critical_record')
    k = float(_lambda_state(system).k)
    acc = _acceptance(system)
    own = bool(acc['arm'] is not None and abs(k-1.0) <= OWN_STATE_RTOL)
    text = (f'the system is at the critical state of its own finite-volume block '
            f'(k_FV - 1 = {k-1.0:.3e})' if own else
            f'the system is not at the critical state of its own finite-volume block '
            f'(k_FV - 1 = {k-1.0:.3e}); noise_sim.flowing_system gives a system the critical '
            'sigma_a and phi0 of the continuous model')
    dx = np.asarray(system.mesh.cell_widths, dtype=float)
    return dict(
        kind='msrnoise.critical_state.critical_record', name=system.name,
        k_fv=k, k_fv_minus_1=k-1.0,
        critical_ratio=acc['ratio'], critical_ratio_rtol=noise_sim.CELL_CRIT_RTOL,
        backward_error_componentwise=acc['backward_error'],
        backward_error_componentwise_rtol=noise_sim.CELL_BACKWARD_RTOL,
        critical_arm=acc['arm'], own_state_rtol=OWN_STATE_RTOL, at_own_state=own, state=text,
        groups=system.G, precursor_families=system.C,
        mesh=dict(n_cells=system.n, length_cm=float(system.mesh.length),
                  dx_min_cm=float(dx.min()), dx_max_cm=float(dx.max())),
        faces=dict(left=system.faces[0], right=system.faces[1]),
        loop_time_s=None if system.loop_time_s is None else float(system.loop_time_s),
        return_fraction=float(system.return_fraction))


def _open_loop_flux(system: noise_sim.NoiseSystem, mode, omega: np.ndarray) -> np.ndarray:
    """H (F,) of the relative fission mode without feedback: the production
    of delta phi over that of phi0. The power response is 1 + H."""
    weight = (system.group_values('nu_sigma_f')[:, None]
              * np.asarray(system.mesh.cell_widths, dtype=float)[None, :])
    power0 = float(np.sum(weight*system.phi0))
    return np.array([np.sum(weight*noise_sim.mode_responses(system, [mode], w)
                            ['delta_phi'][0])/power0 for w in omega])


def critical_offset(system: noise_sim.NoiseSystem, omega_rad_s, feedback=None, *,
                    tol: float = 1.0e-2) -> dict:
    """The estimated relative error that the offset from the system's own
    criticality puts on its responses, |(k_FV - 1) H(omega)| per frequency
    (OFFSET_DEFINITION; derivation in the module docstring, with what it
    holds for). H is the relative flux response, weighted with nu_sigma_f,
    of the system as given to a uniform relative fission perturbation of
    weight 1 in every group: open loop (feedback None) from
    noise_sim.mode_responses, closed loop (a feedback.FeedbackModel) from
    feedback.kernel. G, the relative power response to the same
    perturbation, is returned beside it: 1 + H in an open loop,
    feedback.kernel(...)['power'] in a closed one. It is for the
    zero-frequency forms (1/K_fb at the own state), not for the estimate.

    It estimates the offset only, not the upwind or any other mesh error,
    and it holds where the response is mostly the fundamental mode. It was
    checked up to 1 rad/s against the difference of the two systems, for
    uniform perturbations. Where the source hardly excites that mode the
    estimate can be far too small, at low frequency too: for two absorbers of
    opposite sign, 10 cm from either end of a reflecting slab of 100 cm, and
    a detector at its center, it gives 2.85e-2 at 1e-3 rad/s, where the
    actual difference is 1.54. A small estimate is no proof of a small error
    for such a source. An estimate that is not small (above about 0.3) says
    that the response is not to be trusted.

    For a system at its own state k_FV - 1 is roundoff, about 1e-16 to 1e-12,
    and the estimate is that times |H|. In an open loop |H| has no bound as
    omega falls: one slab of 8 cells gives 7e-5 at 1e-10 rad/s and 0.7 at
    1e-14 rad/s (the digits depend on the slab and on the machine). Such a
    value is the resolution of k_FV, not an offset.

    omega_rad_s: a scalar or 1-D sequence, finite and > 0, without bools. The
    scale of phi0 does not matter: it is first brought to unit production by
    a power of two, in a closed loop too. Returns omega_rad_s, k_fv, k_fv_minus_1,
    gain (G, complex, F), flux_response (H, complex, F), estimate (F),
    exceeds (F, bool: estimate > tol), tol, loop ('open' or 'closed') and
    definition. ValueError: as critical_record, a tol that is not finite and
    > 0, a bool among the frequencies, a gain or an estimate that is not
    finite, and feedback.kernel's refusals."""
    _require_flowing(system, 'critical_offset')
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError(f'critical_offset: tol must be finite and > 0, got {tol!r}')
    # a scalar as a list; a sequence as given: a cast would hide a bool from the check
    _, omega = spectra.frequency_axes([omega_rad_s] if np.ndim(omega_rad_s) == 0 else omega_rad_s)
    system = _at_unit_production(system, 'critical_offset')
    every = (1.0,)*system.G
    mode = noise_sim.fission_mode('uniform relative fission, every group', groups=every)
    if feedback is None:
        flux = _open_loop_flux(system, mode, omega)
        gain = 1.0+flux
    else:
        weighted = noise_sim.Detector(
            'production', kind='uniform', normalization='own',
            groups=tuple(float(v) for v in system.group_values('nu_sigma_f')))
        closed = feedback_mod.kernel(system, feedback, [mode], [weighted], omega)
        flux, gain = closed['K'][:, 0, 0], closed['power'][:, 0]
    k = float(_lambda_state(system).k)
    estimate = np.abs((k-1.0)*flux)
    lost = ~(np.isfinite(gain) & np.isfinite(estimate))
    if lost.any():
        raise ValueError(f'critical_offset: the power response is not finite at omega = '
                         f'{omega[lost].tolist()} rad/s')
    return dict(omega_rad_s=omega, k_fv=k, k_fv_minus_1=k-1.0, gain=gain, flux_response=flux,
                estimate=estimate, exceeds=estimate > tol, tol=tol,
                loop='open' if feedback is None else 'closed', definition=OFFSET_DEFINITION)
