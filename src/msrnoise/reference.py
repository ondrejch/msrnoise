from __future__ import annotations
import numpy as np
from .mesh import Mesh1D
from .operators import check_stagnant_medium

POWER = 1.0  # Legacy name: integrated nu-fission source, NOT thermal watts.


def static_flux(mesh: Mesh1D, medium: dict, power: float = POWER, tol: float = 1e-10) -> np.ndarray:
    """Positive fundamental flux for homogeneous, reflecting, no-flow case.

    `power` is retained for compatibility: integral(nuSigma_f*phi dx), unit area.
    Physical watts need kappaSigma_f and transverse area. This is not a general
    k-eigenvalue or flowing-fuel static solver.
    """
    check_stagnant_medium(medium)
    if not np.isfinite(power) or power <= 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError('source normalization and tolerance must be positive')
    sa, nf = medium['sigma_a'], medium['nu_sigma_f']
    if abs(sa-nf) > tol*max(sa, nf):
        raise ValueError('homogeneous reflecting fundamental state is not critical: sigma_a != nu_sigma_f')
    return np.full(mesh.n_cells, power/(nf*mesh.cell_volumes.sum()))
