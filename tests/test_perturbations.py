"""T3: perturbation source generators.

Sign conventions are pinned end-to-end: a uniform absorption (fission)
perturbation through the flowing machinery at u -> 0 must reproduce the
minus (plus) of the point-kinetics closed form; fission/absorption
equivalence holds in the beta=0 limit; the temperature->density chain is an
absorption scaling; advected waves enforce omega = k*u and travel
(exp(-i*k*x) under exp(+i*omega*t)). The finite-beta
fission forcing (fission_forcing) is pinned against the FV operator itself:
(b_n, b_C) must equal -dA x0, the exact parameter derivative of the
coupled block (A is linear in nu_sigma_f) applied to the static state.
"""
import unittest
import numpy as np
from scipy.sparse.linalg import spsolve
from msrnoise import analytical, detector, flowing, perturbations
from msrnoise import mesh as mesh_mod

L, TAU = 100., 8.
DET = {'type': 'uniform', 'normalization': 'volume_average'}
SIX = [dict(beta=b, **{'lambda': l}) for b, l in zip(
    [.000215, .001424, .001274, .002568, .000748, .000273],
    [.0124, .0305, .111, .301, 1.14, 3.01])]
MED_STAG = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=1e-9)


class SourceSignTests(unittest.TestCase):
    def test_uniform_absorption_matches_closed_form(self):
        m = mesh_mod.slab_1d(L, 64)
        phi0 = np.ones(64)
        shape = perturbations.uniform_shape(m)
        delta = 1e-10
        b = perturbations.absorption_source(phi0, shape, delta)[0]
        self.assertEqual(b.shape, (64,))
        np.testing.assert_allclose(b, -delta*phi0)
        omega = np.geomspace(1e-2, 1e2, 9)
        gk = analytical.g_uniform_1g(omega, 1.0, MED_STAG['v'],
                                     MED_STAG['nu_sigma_f'], SIX)
        for k, w in enumerate(omega):
            x, _ = flowing.solve_coupled(m, MED_STAG, SIX, w, TAU, 1.,
                                         source_n=b)
            g = detector.project(DET, np.asarray(x), m)
            self.assertLess(abs(g-gk[k]*delta)/abs(gk[k]*delta), 1e-6)

    def test_fission_equals_minus_absorption_at_beta_zero(self):
        m = mesh_mod.slab_1d(L, 64)
        phi0 = np.ones(64)
        shape = perturbations.cosine_mode(m, 2*np.pi/L)
        PRE0 = [{'beta': 0.0, 'lambda': .0784}]
        MED = dict(D=1., v=2.2e5, sigma_a=.011, nu_sigma_f=0., u=20.)
        delta = 1e-8
        bf = perturbations.fission_source(phi0, shape, delta)[0]
        ba = perturbations.absorption_source(phi0, shape, -delta)[0]
        np.testing.assert_allclose(bf, ba)
        xf, _ = flowing.solve_coupled(m, MED, PRE0, .7, TAU, 1., source_n=bf)
        xa, _ = flowing.solve_coupled(m, MED, PRE0, .7, TAU, 1., source_n=ba)
        self.assertLess(np.abs(xf-xa).max()/np.abs(xf).max(), 1e-12)

    def test_temperature_density_is_scaled_absorption(self):
        m = mesh_mod.slab_1d(L, 64)
        phi0 = np.ones(64)
        shape = perturbations.gaussian_bump(m, L/2, 10.)
        bt = perturbations.temperature_density_source(phi0, shape, 5., .002)[0]
        ba = perturbations.absorption_source(phi0, shape, -.002*5.)[0]
        np.testing.assert_allclose(bt, ba)

    def test_localized_bump_localizes_response(self):
        m = mesh_mod.slab_1d(L, 64)
        # Deeply subcritical (no fission): diffusion length sqrt(1/.02) ~ 7 cm,
        # so the response must actually localize (a near-critical medium
        # would spread it globally).
        MED = dict(D=1., v=2.2e5, sigma_a=.02, nu_sigma_f=0., u=20.)
        PRE0 = [{'beta': 0.0, 'lambda': .0784}]
        phi0 = np.ones(64)
        shape = perturbations.gaussian_bump(m, L/2, 5.)
        b = perturbations.absorption_source(phi0, shape, 1e-6)[0]
        phi, _ = flowing.solve_coupled(m, MED, PRE0, .7, TAU, 1.,
                                       source_n=b)
        peak = int(np.argmax(np.abs(phi)))
        self.assertLess(abs(m.cell_centers[peak]-L/2), 3.)  # response at the bump
        edge = np.abs(phi[int(.9*64):]).max()/np.abs(phi).max()
        self.assertLess(edge, .05)  # and decays before the far boundary


# Media for the operator-derivative checks (critical, flowing, closed loop).
MED_1G = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
# chi_prompt: the prompt fission spectrum (required for G >= 2,
# TASK-20261004-01); both entries nonzero, so the prompt production of
# either group reaches both neutron rows.
MED_2G = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.005, .019],
              nu_sigma_f=[.01, .012], u=20., scatter=[[0., .0005], [.004, 0.]],
              chi_prompt=[.7, .3])
# Two families with per-group beta and distinct chi.
PRE_2G = [{'beta': [.004, .003], 'chi': [.4, .6], 'lambda': .0784},
          {'beta': [.0025, .0015], 'chi': [.7, .3], 'lambda': .3}]


class FissionForcingOperatorTests(unittest.TestCase):
    """fission_forcing == -dA x0 for nu_sigma_f -> nu_sigma_f + delta*shape,
    with A = flowing.coupled_block_arrays (the FV noise operator) and x0 the
    static state; and solving with (b_n, b_C) reproduces solve(A, -dA x0)."""
    n = 64

    def _static(self, medium, precursors):
        m = mesh_mod.slab_1d(L, self.n)
        crit = flowing.critical_sigma_a(medium, precursors, L, TAU, 1.)
        sa = np.atleast_1d(crit[1] if isinstance(crit, tuple) else crit)
        st = flowing.static_reference_cell_averages(
            medium, precursors, L, TAU, 1., m, sigma_a=sa if sa.size > 1 else float(sa[0]))
        phi0 = np.atleast_2d(np.real(np.asarray(st['phi0'])))  # (G, n)
        G = phi0.shape[0]
        cells = {k: np.repeat(np.atleast_1d(np.asarray(medium[k], dtype=float))[:, None],
                              self.n, axis=1) for k in ('D', 'v', 'nu_sigma_f')}
        cells['sigma_a'] = np.repeat(sa[:, None], self.n, axis=1)
        cells['chi_prompt'] = medium.get('chi_prompt')
        scatter = medium.get('scatter')
        # Static precursors of the FV operator for this phi0 (rows C of A0 x0 = 0).
        A0 = self._block(m, cells, cells['nu_sigma_f'], precursors, scatter, 0.)
        nG = G*self.n
        A_CC = A0[nG:, nG:]
        A_Cn = A0[nG:, :nG]
        C0 = spsolve(A_CC.tocsc(), -(A_Cn@phi0.ravel()))
        x0 = np.concatenate([phi0.ravel(), np.real(C0)])
        return m, cells, scatter, phi0, x0

    @staticmethod
    def _block(m, cells, nsf, precursors, scatter, omega):
        return flowing.coupled_block_arrays(m, cells['D'], cells['v'], cells['sigma_a'], nsf,
                                            20., precursors, omega, TAU, 1., scatter=scatter,
                                            chi_prompt=cells['chi_prompt'])

    def _check(self, medium, precursors, shape_fn, delta, group):
        m, cells, scatter, phi0, x0 = self._static(medium, precursors)
        G, n, C = phi0.shape[0], self.n, len(precursors)
        shape = shape_fn(m)
        d = np.zeros(G)
        if group is None:
            d[:] = delta
        else:
            d[group] = delta
        nsf = cells['nu_sigma_f']
        dA = (self._block(m, cells, nsf+d[:, None]*shape, precursors, scatter, 0.)
              - self._block(m, cells, nsf, precursors, scatter, 0.))
        rhs = -(dA@x0)
        chi_p = cells['chi_prompt']
        b_n, b_C = perturbations.fission_forcing(phi0, shape, delta, precursors, group=group,
                                                 chi_prompt=chi_p)
        self.assertEqual(np.shape(b_n), (G, n))
        self.assertEqual(np.shape(b_C), (C, n))
        # Row-wise rtol, with an absolute floor at 1e-10 of max|-dA x0|: the
        # difference A(nsf + d) - A(nsf) carries rounding of order
        # eps*|A_ii|*|x0| (~1e-12 of the max here) in the far tails of shape.
        scale = np.abs(rhs).max()
        self.assertGreater(scale, 0.)
        for g in range(G):  # neutron rows
            np.testing.assert_allclose(b_n[g], rhs[g*n:(g+1)*n], rtol=1e-8, atol=1e-10*scale)
        for i in range(C):  # precursor rows
            np.testing.assert_allclose(b_C[i], rhs[(G+i)*n:(G+i+1)*n], rtol=1e-8,
                                       atol=1e-10*scale)
            self.assertGreater(np.abs(b_C[i]).max(), 1e-6*scale)  # b_C is not trivially 0
        # The response to the pair equals the direct solve with -dA x0.
        for w in (.7, 10.):
            A = self._block(m, cells, nsf, precursors, scatter, w)
            x_ref = spsolve(A.tocsc(), rhs.astype(complex))
            phi, C_ = flowing.solve_coupled_arrays(
                m, cells['D'], cells['v'], cells['sigma_a'], nsf, 20., precursors, w, TAU, 1.,
                scatter=scatter, source_n=b_n, source_c=b_C, chi_prompt=chi_p)
            x = np.concatenate([np.ravel(phi)]+[np.asarray(c) for c in C_])
            self.assertLess(np.abs(x-x_ref).max()/np.abs(x_ref).max(), 1e-8)
        # v1 fission_source is the TOTAL production of the perturbed group,
        # born with the prompt spectrum: (1-beta_T)^-1 times the
        # operator-consistent neutron forcing in every row; pairing it with
        # b_C double counts the delayed part (the documented pitfall).
        if group is not None:
            beta_T = sum(np.broadcast_to(np.asarray(p['beta'], dtype=float), (G,))[group]
                         for p in precursors)
            fs = perturbations.fission_source(phi0, shape, delta, group, chi_prompt=chi_p)
            fs = np.atleast_2d(fs)
            self.assertEqual(fs.shape, (G, n))
            for g in range(G):
                np.testing.assert_allclose((1.-beta_T)*fs[g], rhs[g*n:(g+1)*n],
                                           rtol=1e-8, atol=1e-10*scale)
            self.assertGreater(np.abs(fs.ravel()-rhs[:G*n]).max(),
                               .5*beta_T*np.abs(fs).max())

    def test_1g_six_families(self):
        self._check(MED_1G, SIX, lambda m: perturbations.cosine_mode(m, 2*np.pi/L), 1e-4, 0)

    def test_2g_fast_group_per_group_beta(self):
        self._check(MED_2G, PRE_2G, lambda m: perturbations.gaussian_bump(m, .4*L, 12.),
                    2e-4, 0)

    def test_2g_thermal_group_per_group_beta(self):
        self._check(MED_2G, PRE_2G, lambda m: perturbations.gaussian_bump(m, .6*L, 8.),
                    -1e-4, 1)

    def test_2g_all_groups_per_group_delta(self):
        self._check(MED_2G, PRE_2G, lambda m: perturbations.cosine_mode(m, np.pi/L),
                    np.array([1e-4, -3e-4]), None)

    def test_beta_zero_reduces_to_fission_source(self):
        m = mesh_mod.slab_1d(L, 16)
        phi0 = 1.+np.linspace(0., 1., 16)
        shape = perturbations.gaussian_bump(m, L/2, 10.)
        b_n, b_C = perturbations.fission_forcing(phi0, shape, 1e-6,
                                                 [{'beta': 0.0, 'lambda': .0784}])
        np.testing.assert_array_equal(b_n, perturbations.fission_source(phi0, shape, 1e-6))
        np.testing.assert_array_equal(b_C, np.zeros((1, 16)))

    def test_input_validation(self):
        m = mesh_mod.slab_1d(L, 8)
        phi0 = np.ones((2, 8))
        shape = perturbations.uniform_shape(m)
        with self.assertRaises(ValueError):
            perturbations.fission_forcing(phi0, shape, 1e-4, PRE_2G, group=2)
        with self.assertRaises(ValueError):
            perturbations.fission_forcing(phi0, shape[:-1], 1e-4, PRE_2G)
        with self.assertRaises(ValueError):
            perturbations.fission_forcing(phi0, shape, [1e-4, 1e-4], PRE_2G, group=0)
        with self.assertRaises(ValueError):  # multi-group needs chi, as the solver does
            perturbations.fission_forcing(phi0, shape, 1e-4, [{'beta': .006, 'lambda': .08}])


class AdvectedWaveTests(unittest.TestCase):
    def test_omega_ku_consistency_enforced(self):
        m = mesh_mod.slab_1d(L, 64)
        k, u = 2*np.pi/50., 20.
        shape = perturbations.advected_wave_shape(m, k, u, k*u)  # ok
        # A pattern frozen in the salt, cos(k*(x - u*t)) with omega = k*u, has
        # the travelling amplitude exp(-i*k*x) under exp(+i*omega*t); the old
        # real cos(k*x) was a standing wave (review.g1 M1).
        np.testing.assert_allclose(shape, np.exp(-1j*k*m.cell_centers),
                                   rtol=0., atol=1e-14)
        with self.assertRaises(ValueError):
            perturbations.advected_wave_shape(m, k, u, 1.5*k*u)

    def test_advected_wave_source_solves(self):
        m = mesh_mod.slab_1d(L, 64)
        MED = dict(D=1., v=2.2e5, sigma_a=.011, nu_sigma_f=.01, u=20.)
        k, u = 2*np.pi/50., 20.
        shape = perturbations.advected_wave_shape(m, k, u, k*u)
        b = perturbations.absorption_source(np.ones(64), shape, 1e-6)[0]
        phi, _ = flowing.solve_coupled(m, MED, SIX[:1], k*u, TAU, 1.,
                                       source_n=b)
        self.assertTrue(np.all(np.isfinite(phi)))
        self.assertGreater(np.abs(phi).max(), 0.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
