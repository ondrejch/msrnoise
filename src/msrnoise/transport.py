"""Prescribed-source precursor transport references, NOT a coupled MSR solver.

Constant positive velocity, unit cross section, no axial diffusion. Harmonic
convention exp(+i*omega*t). The external loop is a pure delay with decay, and
may return a fraction r of the outlet concentration. No neutron feedback here.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from .mesh import Mesh1D


def loop_transfer(omega, decay: float, transit_time_s: float,
                  return_fraction: float = 1.):
    w = np.asarray(omega, dtype=float)
    if (np.any(~np.isfinite(w)) or not np.isfinite(decay) or decay <= 0
            or not np.isfinite(transit_time_s) or transit_time_s < 0
            or not np.isfinite(return_fraction) or not 0 <= return_fraction <= 1):
        raise ValueError('finite omega, positive decay, nonnegative time, and return_fraction in [0,1] required')
    return return_fraction*np.exp(-(decay+1j*w)*transit_time_s)


def precursor_operator(mesh: Mesh1D, velocity_cm_s: float, decay: float,
                       omega: float, loop_time_s: float | None = None,
                       return_fraction: float = 1.) -> sp.csc_matrix:
    """First-order conservative upwind balance for cell-average C.

    Inlet C_in = H*C_out + inlet_addition; C_out is the upwind last cell.
    loop_time_s=None gives H=0, an open inlet. Inlet addition belongs on RHS.
    """
    if not np.isfinite(velocity_cm_s) or velocity_cm_s <= 0:
        raise ValueError('this transport reference requires positive velocity')
    h = loop_transfer(omega, decay, 0. if loop_time_s is None else loop_time_s,
                      return_fraction)
    if np.ndim(h) != 0:
        raise ValueError('operator requires scalar omega')
    if loop_time_s is None:
        h = 0j
    rates = velocity_cm_s/mesh.cell_widths
    n = mesh.n_cells
    a = sp.diags([decay+1j*omega+rates], [0], shape=(n, n), format='csc')
    if n > 1:
        a += sp.diags([-rates[1:]], [-1], shape=(n, n), format='csc')
    return (a+sp.csc_matrix(([-rates[0]*h], ([0], [n-1])), shape=(n, n))).tocsc()


def solve_precursor(mesh: Mesh1D, velocity_cm_s: float, decay: float, omega: float,
                    source, loop_time_s: float | None = None,
                    return_fraction: float = 1., inlet_addition: complex = 0.) -> np.ndarray:
    a = precursor_operator(mesh, velocity_cm_s, decay, omega, loop_time_s, return_fraction)
    src = np.asarray(source, dtype=complex)
    if src.ndim == 0:
        src = np.full(mesh.n_cells, src, dtype=complex)
    if src.shape != (mesh.n_cells,) or not np.all(np.isfinite(src)) or not np.isfinite(inlet_addition):
        raise ValueError('source must be finite scalar/cell vector; inlet addition finite')
    rhs = src.copy()
    rhs[0] += velocity_cm_s/mesh.cell_widths[0]*inlet_addition
    return spsolve(a, rhs)


def uniform_source_exact(mesh: Mesh1D, velocity_cm_s: float, decay: float,
                         omega: float, source: complex,
                         loop_time_s: float | None = None,
                         return_fraction: float = 1., inlet_addition: complex = 0.) -> dict:
    """Independent characteristic solution, returned as exact CELL AVERAGES."""
    if not np.isfinite(velocity_cm_s) or velocity_cm_s <= 0:
        raise ValueError('positive velocity required')
    h = loop_transfer(omega, decay, 0. if loop_time_s is None else loop_time_s, return_fraction)
    if np.ndim(h) != 0 or not np.isfinite(source) or not np.isfinite(inlet_addition):
        raise ValueError('scalar finite omega, source and inlet addition required')
    a = decay+1j*omega
    z = a*mesh.length/velocity_cm_s
    particular = source/a
    if loop_time_s is None:
        h, denominator = 0j, 1.+0j
    else:
        # 1-r*exp(-a*(tau_core+tau_loop)), without cancellation.
        denominator = ((1-return_fraction)-return_fraction*np.expm1(
            -a*(mesh.length/velocity_cm_s+loop_time_s)))
    cin = (h*particular*(-np.expm1(-z))+inlet_addition)/denominator
    cout = cin*np.exp(-z)+particular*(-np.expm1(-z))
    left = mesh.cell_centers-mesh.cell_widths/2
    zd = a*mesh.cell_widths/velocity_cm_s
    cell_factor = np.exp(-a*left/velocity_cm_s)*(-np.expm1(-zd))/zd
    return {'cell_average': particular+(cin-particular)*cell_factor,
            'inlet': cin, 'outlet': cout}
