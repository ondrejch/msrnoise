"""T2 (msrnoise side): BasisState serialization and noise kernels from a
synthetic multigroup basis (the MPACT driver is external; msrnoise provides
the frequency response). The kernel orientation K[omega, j, r] (source cell
j, response cell r) is pinned exactly against direct FV solves with the
same unit source; kernel columns are cross-checked against the
independent shooting reference with the identical per-cell source."""
import tempfile
import unittest
import numpy as np
from msrnoise import flowing, mpact, shooting
from msrnoise import mesh as mesh_mod

try:  # h5py is only in the optional 'io' extra (CI installs '.[test]')
    import h5py  # noqa: F401
    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

L, TAU = 100., 8.
# chi_prompt: the prompt fission spectrum (required for G >= 2,
# TASK-20261004-01), every prompt fission neutron born fast.
MGC = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.005, .019],
           nu_sigma_f=[.01, .01], u=20., scatter=[[0., .0005], [.004, 0.]],
           chi_prompt=[1., 0.])
MGP = [{'beta': [.0064, .0064], 'chi': [.4, .6], 'lambda': .0784}]


def critical_basis(n=32):
    m = mesh_mod.slab_1d(L, n)
    crit = flowing.critical_sigma_a(MGC, MGP, L, TAU, 1.)
    assert isinstance(crit, tuple)
    _, sa = crit
    med = dict(MGC, sigma_a=sa)
    st = flowing.static_reference_cell_averages(med, MGP, L, TAU, 1., m)
    phi0 = np.real(np.asarray(st['phi0']))
    D = np.repeat(np.asarray(MGC['D'])[:, None], n, axis=1)
    v = np.repeat(np.asarray(MGC['v'])[:, None], n, axis=1)
    nsf = np.repeat(np.asarray(MGC['nu_sigma_f'])[:, None], n, axis=1)
    sa_cells = np.asarray(sa)[:, None]+np.zeros((2, n))
    return mpact.BasisState(m, D, v, sa_cells, nsf, 20.,
                            np.asarray(MGC['scatter']), phi0, MGP,
                            chi_prompt=MGC['chi_prompt'])


class BasisStateTests(unittest.TestCase):
    def test_npz_roundtrip(self):
        basis = critical_basis()
        with tempfile.TemporaryDirectory() as d:
            p = f'{d}/basis.npz'
            basis.to_npz(p)
            b2 = mpact.BasisState.from_npz(p)
            np.testing.assert_array_equal(b2.mesh.cell_centers,
                                          basis.mesh.cell_centers)
            np.testing.assert_array_equal(b2.phi0, basis.phi0)
            np.testing.assert_array_equal(b2.chi_prompt, basis.chi_prompt)
            self.assertEqual(b2.precursors[0]['lambda'], .0784)

    @unittest.skipUnless(HAVE_H5PY, 'h5py not installed (optional io extra)')
    def test_hdf5_roundtrip(self):
        basis = critical_basis()
        with tempfile.TemporaryDirectory() as d:
            p = f'{d}/basis.h5'
            basis.to_hdf5(p)
            b2 = mpact.BasisState.from_hdf5(p)
            np.testing.assert_array_equal(b2.phi0, basis.phi0)
            np.testing.assert_array_equal(b2.scatter, basis.scatter)
            np.testing.assert_array_equal(b2.chi_prompt, basis.chi_prompt)
            self.assertEqual(b2.G, 2)

    def test_validation(self):
        basis = critical_basis()
        with self.assertRaises(ValueError):
            mpact.BasisState(basis.mesh, basis.D, basis.v, basis.sigma_a,
                             basis.nu_sigma_f, u=0.,  # flow required
                             scatter=basis.scatter, phi0=basis.phi0,
                             precursors=MGP, chi_prompt=basis.chi_prompt)


class NoiseKernelTests(unittest.TestCase):
    def test_kernel_orientation_matches_direct_fv_solve(self):
        # K[wi, j, :] is the response_group flux at every cell r to a unit
        # absorption perturbation in cell j of pert_group: the same FV
        # operator solved directly with that one-cell source must agree to
        # round-off. A transposed kernel K[wi, :, j] misses by 2e-3 to 1.5e-2.
        basis = critical_basis(n=32)
        n = 32
        omegas = np.array([1.0, 10.0])
        for pg, rg in ((0, 0), (0, 1), (1, 0), (1, 1)):
            K = mpact.noise_kernel(basis, omegas, TAU, 1., pert_group=pg,
                                   response_group=rg)
            self.assertEqual((K['pert_group'], K['response_group']), (pg, rg))
            kern = K['kernel']
            self.assertEqual(kern.shape, (2, n, n))
            for wi, w in enumerate(omegas):
                # The kernel is not symmetric, so orientation is observable.
                asym = np.abs(kern[wi]-kern[wi].T).max()/np.abs(kern[wi]).max()
                self.assertGreater(asym, 1e-3)
                for j in (0, 5, 16, 31):
                    source = np.zeros((2, n), dtype=complex)
                    source[pg, j] = -basis.phi0[pg, j]
                    phi, _ = flowing.solve_coupled_arrays(
                        basis.mesh, basis.D, basis.v, basis.sigma_a,
                        basis.nu_sigma_f, basis.u, basis.precursors, float(w),
                        TAU, 1., scatter=basis.scatter, source_n=source,
                        chi_prompt=basis.chi_prompt)
                    ref = np.asarray(phi[rg])
                    rel = np.abs(kern[wi, j, :]-ref).max()/np.abs(ref).max()
                    self.assertLess(rel, 1e-12, (pg, rg, w, j))

    def test_kernel_columns_match_shooting(self):
        basis = critical_basis(n=32)
        # omega >= 1: above the near-critical pole band where the FV's
        # O(dx) off-criticality is amplified (same exclusion as the cases).
        omegas = np.array([1.0, 10.0])
        K = mpact.noise_kernel(basis, omegas, TAU, 1.)
        self.assertEqual(K['kernel'].shape, (2, 32, 32))
        n = 32
        for j in (0, 8, 16, 31):
            source = np.zeros((2, n), dtype=complex)
            source[0, j] = -basis.phi0[0, j]  # unit absorption in cell j
            for wi, w in enumerate(omegas):
                sh = shooting.harmonic_source_cell_averages(
                    dict(MGC, sigma_a=np.asarray(basis.sigma_a)[:, 0]), MGP,
                    L, basis.mesh, float(w), TAU, 1., source)
                rel = np.abs(K['kernel'][wi, j, :]-sh[0])/np.abs(sh[0]).max()
                self.assertLess(rel.max(), 5e-2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
