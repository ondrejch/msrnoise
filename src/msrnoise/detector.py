from __future__ import annotations
import numpy as np
from .mesh import Mesh1D


def project(detector_cfg: dict, delta_phi: np.ndarray, mesh: Mesh1D) -> np.ndarray:
    """Ideal volume average, not a calibrated ex-core count-rate detector."""
    if detector_cfg['type'] != 'uniform':
        raise ValueError(f"unknown detector type: {detector_cfg['type']}")
    if detector_cfg.get('normalization', 'volume_average') != 'volume_average':
        raise ValueError('unsupported detector normalization')
    data = np.asarray(delta_phi)
    if data.ndim < 1 or data.shape[-1] != mesh.n_cells or not np.all(np.isfinite(data)):
        raise ValueError('finite input required with cells on the final axis')
    return np.sum(data*mesh.cell_volumes, axis=-1)/mesh.cell_volumes.sum()


def project_static(detector_cfg: dict, phi0: np.ndarray, mesh: Mesh1D) -> float:
    return float(project(detector_cfg, phi0, mesh))


def electronics_response(omega: np.ndarray, gain: float = 1., time_constant_s: float = 0., delay_s: float = 0.) -> np.ndarray:
    """Optional first-order electronics response; not an attenuation model."""
    w = np.asarray(omega, dtype=float)
    if (np.any(~np.isfinite(w)) or not np.isfinite(gain)
            or not np.isfinite(time_constant_s) or time_constant_s < 0
            or not np.isfinite(delay_s) or delay_s < 0):
        raise ValueError('finite arguments and nonnegative time constant/delay required')
    return gain*np.exp(-1j*w*delay_s)/(1+1j*w*time_constant_s)
