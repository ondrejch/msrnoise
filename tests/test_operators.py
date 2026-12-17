from __future__ import annotations

import numpy as np
import pytest

from msrnoise import mesh as mesh_mod
from msrnoise import operators, reference

MEDIUM = {"D": 1.0, "v": 2.2e5, "sigma_a": 1.0e-2, "nu_sigma_f": 1.0e-2, "u": 0.0}


@pytest.fixture(scope="module")
def mesh():
    return mesh_mod.slab_1d(100.0, 64)


def test_leakage_rows_sum_zero(mesh):
    L = mesh_mod.laplacian_reflecting(mesh, MEDIUM["D"])
    assert np.allclose(L.sum(axis=1), 0.0, atol=1e-14)


def test_laplacian_symmetric(mesh):
    L = mesh_mod.laplacian_reflecting(mesh, MEDIUM["D"])
    assert np.allclose(L.toarray(), L.toarray().T, atol=1e-14)


def test_static_flux_uniform_and_normalized(mesh):
    phi0 = reference.static_flux(mesh, MEDIUM, power=1.0)
    assert np.allclose(phi0, phi0.mean(), rtol=1e-8)
    integral = np.sum(MEDIUM["nu_sigma_f"] * phi0 * mesh.cell_widths)
    assert integral == pytest.approx(1.0, rel=1e-12)


def test_noncritical_medium_raises():
    bad = dict(MEDIUM, sigma_a=1.5e-2)
    m = mesh_mod.slab_1d(100.0, 16)
    with pytest.raises(ValueError):
        reference.static_flux(m, bad)


def test_noise_block_structure(mesh):
    precursors = [{"beta": 0.0064, "lambda": 0.0784}]
    A = operators.noise_block(mesh, MEDIUM, precursors, omega=1.0)
    assert A.shape == (2 * mesh.n_cells, 2 * mesh.n_cells)
    assert np.all(np.isfinite(A.toarray()))


def test_noise_block_no_precursors(mesh):
    A = operators.noise_block(mesh, MEDIUM, [], omega=1.0)
    assert A.shape == (mesh.n_cells, mesh.n_cells)
