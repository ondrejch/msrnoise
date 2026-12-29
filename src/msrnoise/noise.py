from __future__ import annotations
import numpy as np
from scipy.sparse.linalg import splu
from .mesh import Mesh1D
from .operators import noise_block, noise_operator_reduced


def frequency_grid(freq_cfg: dict) -> np.ndarray:
    lo, hi, n = freq_cfg['min'], freq_cfg['max'], freq_cfg['n_points']
    if freq_cfg.get('unit', 'rad/s') != 'rad/s':
        raise ValueError('frequency must be in rad/s')
    if (not np.isfinite(lo) or not np.isfinite(hi) or not 0 < lo < hi
            or isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2):
        raise ValueError('frequency requires 0 < min < max and integer n_points >= 2')
    if freq_cfg['spacing'] == 'log':
        return np.geomspace(lo, hi, n)
    if freq_cfg['spacing'] == 'linear':
        return np.linspace(lo, hi, n)
    raise ValueError('frequency spacing must be log or linear')


def solve_noise_sweep(mesh: Mesh1D, medium: dict, precursors: list[dict],
                      noise_case: dict, phi0: np.ndarray) -> dict:
    """Solve unit absorption sensitivity, then scale by signed/zero amplitude.

    Unit response is an infinitesimal derivative, not a finite 1/cm event.
    Componentwise backward error is measured against the full block equations.
    """
    omega = frequency_grid(noise_case['frequency'])
    perturbation = noise_case['perturbation']
    if perturbation.get('type', 'sigma_a_modulation') != 'sigma_a_modulation':
        raise ValueError('only sigma_a_modulation is implemented')
    amplitude = perturbation['delta_sigma_a']
    phi0 = np.asarray(phi0, dtype=float)
    if (not np.isfinite(amplitude) or phi0.shape != (mesh.n_cells,)
            or np.any(~np.isfinite(phi0)) or np.any(phi0 <= 0)):
        raise ValueError('finite amplitude and positive finite cell vector required')
    n = mesh.n_cells
    response = np.empty((omega.size, n), dtype=complex)
    backward_error = np.empty(omega.size)
    b = np.zeros(n*(1+len(precursors)), dtype=complex)
    b[:n] = -phi0
    for k, w in enumerate(omega):
        reduced = noise_operator_reduced(mesh, medium, precursors, w)
        response[k] = splu(reduced).solve(-phi0)
        full_x = np.concatenate([response[k]]+[
            p['beta']*medium['nu_sigma_f']*response[k]/(p['lambda']+1j*w)
            for p in precursors])
        full_a = noise_block(mesh, medium, precursors, w)
        denominator = abs(full_a)@abs(full_x)+abs(b)
        residual = abs(full_a@full_x-b)
        backward_error[k] = np.max(np.divide(residual, denominator,
            out=np.zeros_like(residual), where=denominator != 0))
    delta_phi = amplitude*response
    if not np.all(np.isfinite(response)) or not np.all(np.isfinite(backward_error)):
        raise FloatingPointError('non-finite noise solve')
    return dict(omega=omega, delta_phi=delta_phi, transfer_phi=response,
        delta_sigma_a=amplitude, backward_error=backward_error,
        max_relative_flux_amplitude=float(np.max(abs(delta_phi/phi0))))
