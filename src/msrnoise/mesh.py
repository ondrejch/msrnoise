from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp

@dataclass(frozen=True)
class Mesh1D:
    """Contiguous slab cells, unit transverse area; lengths are in cm."""
    cell_centers: np.ndarray
    cell_widths: np.ndarray
    length: float

    def __post_init__(self):
        w = np.array(self.cell_widths, dtype=float, copy=True)
        x = np.array(self.cell_centers, dtype=float, copy=True)
        if (w.ndim != 1 or not w.size or x.shape != w.shape
                or not np.all(np.isfinite(w)) or np.any(w <= 0)
                or not np.all(np.isfinite(x)) or not np.isfinite(self.length)
                or self.length <= 0):
            raise ValueError("finite, positive contiguous cell widths required")
        if not np.allclose(x, np.cumsum(w, dtype=np.longdouble)-w/2, rtol=1e-12, atol=1e-12):
            raise ValueError("centers must match contiguous cells starting at x=0")
        if not np.isclose(w.sum(), self.length, rtol=1e-12, atol=1e-12):
            raise ValueError("cell widths must sum to length")
        x.setflags(write=False)
        w.setflags(write=False)
        object.__setattr__(self, 'cell_centers', x)
        object.__setattr__(self, 'cell_widths', w)

    @property
    def n_cells(self) -> int:
        return self.cell_centers.size

    @property
    def cell_volumes(self) -> np.ndarray:
        return self.cell_widths


def slab_1d(length: float, n_cells: int) -> Mesh1D:
    if (isinstance(n_cells, bool) or not isinstance(n_cells, (int, np.integer))
            or n_cells < 1 or not np.isfinite(length) or length <= 0):
        raise ValueError("positive length and integer n_cells required")
    dx = length/n_cells
    return Mesh1D((np.arange(n_cells)+0.5)*dx, np.full(n_cells, dx), length)


def laplacian_reflecting(mesh: Mesh1D, D: float) -> sp.csc_matrix:
    """FV divergence(D grad); V L is symmetric on graded cells. Sparse output."""
    if not np.isfinite(D) or D <= 0:
        raise ValueError("D must be finite and positive")
    n = mesh.n_cells
    if n == 1:
        return sp.csc_matrix((1, 1))
    t = D/np.diff(mesh.cell_centers)
    upper, lower = t/mesh.cell_widths[:-1], t/mesh.cell_widths[1:]
    diag = np.zeros(n)
    diag[:-1] -= upper
    diag[1:] -= lower
    return sp.diags([lower, diag, upper], [-1, 0, 1], format='csc')
