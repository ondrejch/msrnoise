"""Face-conductance references of card TASK-20261201-01 R4b2-1 (test
helper, not a test module).

* ``old_leakage``, ``old_transverse_bands``: transcriptions of
  ``flowing.leakage`` and ``fv2d._transverse_bands`` at the base cef97dcf
  (the harmonic mean D_f = 2 D_i D_(i+1)/(D_i + D_(i+1)) over the centre
  distance at EVERY interior face; the input checks of ``leakage`` left
  out), arithmetic token for token, so that a test can patch them in and
  compare the head with the old rule bit for bit. Their bitwise agreement
  with the base code is pinned by ``tests/test_flow_percell_scatter.py``
  (the 2ee6378 digests reproduced under the old rule) and was checked
  against an export of cef97dcf (R4b2-1 test author, 2026-12-09: 5600
  operators of the 200 + 200 cases of ``tests/test_face_conductance.py``,
  every face kind, bit for bit).
* ``fires``: the card's branch condition, exact float ``!=`` of the widths
  and of D at a face.
* ``series_k``: K = 2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i), the card's
  expression.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from msrnoise import flowing


def fires(widths, D) -> np.ndarray:
    """(n-1,) bool: the face takes K (both the widths and D differ, exact)."""
    w = np.asarray(widths, dtype=float)
    D = np.asarray(D, dtype=float)
    return (w[:-1] != w[1:]) & (D[:-1] != D[1:])


def series_k(widths, D) -> np.ndarray:
    """(n-1,) K of every face (whether it fires or not)."""
    w = np.asarray(widths, dtype=float)
    D = np.asarray(D, dtype=float)
    return 2.0*D[:-1]*D[1:]/(w[:-1]*D[1:]+w[1:]*D[:-1])


def old_leakage(mesh, D, left: str = 'reflecting', right: str = 'reflecting',
                gamma_left=None, gamma_right=None) -> sp.csc_matrix:
    """``flowing.leakage`` of the base (harmonic mean everywhere)."""
    D = np.asarray(D, dtype=float)
    n = mesh.n_cells
    dx = mesh.cell_widths
    c = np.diff(mesh.cell_centers)
    upper = np.zeros(n-1)
    lower = np.zeros(n-1)
    diag = np.zeros(n)
    for i in range(n-1):
        D_if = 2.0*D[i]*D[i+1]/(D[i]+D[i+1])
        upper[i] = D_if/c[i]/dx[i]
        lower[i] = D_if/c[i]/dx[i+1]
    diag[:-1] -= upper
    diag[1:] -= lower
    if left == 'zero_flux':
        diag[0] -= 2.0*D[0]/dx[0]/dx[0]
    elif left != 'reflecting':
        diag[0] -= flowing._face_gamma(left, gamma_left, 'gamma_left')/dx[0]
    if right == 'zero_flux':
        diag[-1] -= 2.0*D[-1]/dx[-1]/dx[-1]
    elif right != 'reflecting':
        diag[-1] -= flowing._face_gamma(right, gamma_right, 'gamma_right')/dx[-1]
    return sp.diags([lower, diag, upper], [-1, 0, 1], format='csc')


def old_transverse_bands(grid, Dc, left: str, right: str, order: int) -> tuple:
    """``fv2d._transverse_bands`` of the base (harmonic mean everywhere)."""
    m = grid.x_mesh
    n = m.n_cells
    dx = m.cell_widths
    c = np.diff(m.cell_centers)
    V = grid.transverse_volumes()
    A = grid.transverse_face_areas()
    upper = np.zeros(n-1)
    lower = np.zeros(n-1)
    diag = np.zeros(n)
    for i in range(n-1):
        D_if = 2.0*Dc[i]*Dc[i+1]/(Dc[i]+Dc[i+1])
        upper[i] = D_if*A[i+1]/c[i]/V[i]
        lower[i] = D_if*A[i+1]/c[i]/V[i+1]
    diag[:-1] -= upper
    diag[1:] -= lower
    if left == 'zero_flux' and grid.geometry != 'rz':
        diag[0] -= 2.0*Dc[0]*A[0]/dx[0]/V[0]
    if right == 'zero_flux':
        diag[-1] -= 2.0*Dc[-1]*A[-1]/dx[-1]/V[-1]
    if order:
        cc = np.asarray(m.cell_centers, dtype=float)
        diag -= Dc*float(order*order)/(cc*cc)
    return lower, diag, upper


def old_rule(monkeypatch) -> None:
    """Patch both old-rule functions into the package (the 1-D leakage,
    hence every fv2d column, and the fv2d transverse bands)."""
    from msrnoise import fv2d
    monkeypatch.setattr(flowing, 'leakage', old_leakage)
    monkeypatch.setattr(fv2d, '_transverse_bands', old_transverse_bands)
