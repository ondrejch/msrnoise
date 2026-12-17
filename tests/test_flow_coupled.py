"""Coupled flowing-fuel reference: FV vs independent matrix-exponential checks."""
import unittest
import numpy as np
from scipy.sparse.linalg import spsolve
from msrnoise import mesh, operators, flowing

MED = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
L = 100.
TAU = 8.
PRE = [{'beta': .0065, 'lambda': .0784}]
SIX = [dict(beta=b, **{'lambda': l}) for b, l in zip(
    [.000215, .001424, .001274, .002568, .000748, .000273],
    [.0124, .0305, .111, .301, 1.14, 3.01])]

# Multi-group test media. chi_prompt is the prompt fission spectrum
# (required for G >= 2, TASK-20261004-01): every prompt fission neutron is
# born fast, the standard two-group spectrum.
# MG_SCAT is subcritical (its critical sigma_a scale is 0.926 with this
# spectrum; sigma_a = 1.6 x MG_CRIT's, whose critical scale is 1.48: the old
# in-group fixture's .0065/.024 would be supercritical).
MG_SCAT = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.008, .0304],
               nu_sigma_f=[.01, .01], u=20.,
               scatter=[[0., .0005], [.004, 0.]], chi_prompt=[1., 0.])
MG_PRE = [{'beta': [.0065, .0065], 'chi': [.4, .6], 'lambda': .0784}]
MG_CRIT = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.005, .019],
               nu_sigma_f=[.01, .01], u=20.,
               scatter=[[0., .0005], [.004, 0.]], chi_prompt=[1., 0.])
MG_CRIT_PRE = [{'beta': [.0065, .0065], 'chi': [.4, .6], 'lambda': .0784}]

# Boundary test medium (precursor-degenerate so a clean 1-G analytic exists)
BC_MED = dict(D=1., v=2e5, sigma_a=.02, nu_sigma_f=0., u=20.)
BC_PRE = [{'beta': 0.0, 'lambda': .0784}]


def order(e1, e2):
    return float(np.real(np.log2(e1/e2)))


class FlowCoupledTests(unittest.TestCase):
    def test_stagnant_block_limit(self):
        m = mesh.slab_1d(L, 32)
        for omega in (0., .7, 1.):
            cb = flowing.coupled_block(m, dict(MED, u=1e-9), PRE, omega, None, 1.).toarray()
            nb = operators.noise_block(m, dict(MED, u=0.), PRE, omega).toarray()
            self.assertLess(np.linalg.norm(cb-nb)/np.linalg.norm(nb), 1e-8)

    def test_criticality_stagnant_limit(self):
        sa = flowing.critical_sigma_a(dict(MED, u=1e-2), PRE, L, TAU, 1.)
        self.assertAlmostEqual(sa, MED['nu_sigma_f'], delta=1e-3)

    def test_criticality_flow_feedback(self):
        nu = MED['nu_sigma_f']
        sa20 = flowing.critical_sigma_a(MED, PRE, L, TAU, 1.)
        self.assertLess(sa20, nu)  # flowing loses precursors -> lower absorption
        # longer loop decay -> more loss -> lower sigma_a_crit
        sa_longloop = flowing.critical_sigma_a(MED, PRE, L, 80., 1.)
        self.assertLess(sa_longloop, sa20)
        # higher velocity (less in-core precursor buildup) -> less delayed
        # production -> lower reactivity -> lower sigma_a_crit
        sa_fast = flowing.critical_sigma_a(dict(MED, u=200.), PRE, L, TAU, 1.)
        self.assertLess(sa_fast, sa20)

    def test_steady_source_convergence(self):
        med = dict(MED, sigma_a=.011)  # subcritical
        errs = []
        for n in (16, 32, 64):
            m = mesh.slab_1d(L, n)
            phi, C = flowing.solve_coupled(m, med, PRE, 0., TAU, 1., source_n=np.ones(n))
            phx, Cx = flowing.steady_source_cell_averages(med, PRE, L, TAU, 1., m, 1.)
            errs.append((np.linalg.norm(phi-phx)/np.linalg.norm(phx),
                         np.linalg.norm(C[0]-Cx[0])/np.linalg.norm(Cx[0])))
        # Flux and precursor both limited by the first-order upwind precursor
        # coupling; verify ~1st-order convergence of both.
        self.assertAlmostEqual(order(errs[0][0], errs[1][0]), 1., delta=.3)
        self.assertAlmostEqual(order(errs[1][0], errs[2][0]), 1., delta=.3)
        self.assertLess(order(errs[0][1], errs[1][1]), 1.6)

    def test_static_critical_positivity(self):
        sa = flowing.critical_sigma_a(MED, PRE, L, TAU, 1.)
        m = mesh.slab_1d(L, 32)
        r = flowing.static_reference_cell_averages(dict(MED, sigma_a=sa), PRE, L, TAU, 1., m)
        self.assertGreater(r['phi0'].min(), 0.)
        for c in r['C0']:
            self.assertGreater(c.min(), 0.)
        integ = np.sum(np.real(r['phi0'])*MED['nu_sigma_f']*m.cell_widths)
        self.assertAlmostEqual(abs(integ), 1., places=12)

    def test_static_normalization_uses_region_nu_sigma_f(self):
        # Artifact contract is integral(nu_sf(x) phi dx)=1. The outer medium
        # nu_sigma_f is the wrong weight when regions differ.
        PRE0 = [{'beta': 0.0, 'lambda': .0784}]
        medL = dict(D=1., v=2.2e5, sigma_a=.02, nu_sigma_f=.03, u=20.)
        medR = dict(D=4., v=2.2e5, sigma_a=.012, nu_sigma_f=.015, u=20.)
        regions = [dict(x0=0., x1=L/2, medium=medL),
                   dict(x0=L/2, x1=L, medium=medR)]
        sa = flowing.critical_sigma_a(medL, PRE0, L, TAU, 1., regions)
        m = mesh.slab_1d(L, 64)
        st = flowing.static_reference_cell_averages(
            medL, PRE0, L, TAU, 1., m, sigma_a=sa, regions=regions)
        phi = np.real(np.asarray(st['phi0']))
        nsf = np.where(np.arange(m.n_cells) < m.n_cells//2,
                       medL['nu_sigma_f'], medR['nu_sigma_f'])
        self.assertAlmostEqual(abs(np.sum(phi*nsf*m.cell_widths)), 1., places=12)
        outer = abs(np.sum(phi*medL['nu_sigma_f']*m.cell_widths))
        self.assertGreater(abs(outer-1.), 1e-3)

    def test_harmonic_convergence(self):
        sa = flowing.critical_sigma_a(MED, PRE, L, TAU, 1.)
        med = dict(MED, sigma_a=sa)
        errs = []
        for n in (16, 32, 64):
            m = mesh.slab_1d(L, n)
            ph0 = flowing.static_reference_cell_averages(med, PRE, L, TAU, 1., m)['phi0']
            phi, _ = flowing.solve_coupled(m, med, PRE, .7, TAU, 1., source_n=-1e-8*ph0)
            ref = flowing.harmonic_reference_cell_averages(med, PRE, m, .7, TAU, 1., 1e-8)
            errs.append(np.linalg.norm(phi-ref)/np.linalg.norm(ref))
        self.assertLess(errs[0], 1e-2)
        self.assertLess(order(errs[0], errs[1]), 1.6)  # upwind-limited

    def test_harmonic_regions(self):
        # Harmonic reference with two material regions of different D,
        # sigma_a AND nu_sigma_f: per-region sigma must be scaled by the
        # common critical factor (not overwritten by the root medium's
        # critical values), and the reference's steady-state normalization
        # must weight with the local (region) nu_sigma_f, as the static
        # reference does. With .03/.015 the outer-medium weight would scale
        # the reference by ~0.9 and break the second-order convergence.
        PRE0 = [{'beta': 0.0, 'lambda': .0784}]
        medL = dict(D=1., v=2.2e5, sigma_a=.02, nu_sigma_f=.03, u=20.)
        medR = dict(D=4., v=2.2e5, sigma_a=.012, nu_sigma_f=.015, u=20.)
        regions = [dict(x0=0., x1=L/2, medium=medL),
                   dict(x0=L/2, x1=L, medium=medR)]
        sa = flowing.critical_sigma_a(medL, PRE0, L, TAU, 1., regions)
        scale = np.atleast_1d(np.asarray(sa, dtype=float))/medL['sigma_a']
        errs = []
        for n in (64, 128, 256):
            m = mesh.slab_1d(L, n)
            ph0 = flowing.static_reference_cell_averages(
                medL, PRE0, L, TAU, 1., m, sigma_a=sa, regions=regions)['phi0']
            left = np.arange(n) < n//2
            sac = np.where(left, medL['sigma_a'], medR['sigma_a'])*scale
            nsf = np.where(left, medL['nu_sigma_f'], medR['nu_sigma_f'])
            # Regions differ materially in the production weight.
            outer = np.sum(np.real(ph0)*medL['nu_sigma_f']*m.cell_widths)
            local = np.sum(np.real(ph0)*nsf*m.cell_widths)
            self.assertGreater(abs(local/outer-1.), .05)
            phi, _ = flowing.solve_coupled_arrays(
                m, np.where(left, 1., 4.), 2.2e5, sac, nsf, 20.,
                PRE0, .7, TAU, 1., source_n=-1e-8*ph0)
            ref = flowing.harmonic_reference_cell_averages(
                medL, PRE0, m, .7, TAU, 1., 1e-8, regions=regions)
            errs.append(np.linalg.norm(phi-ref)/np.linalg.norm(ref))
        self.assertLess(errs[0], 1e-1)
        self.assertLess(errs[2], 1e-2)
        self.assertAlmostEqual(order(errs[0], errs[1]), 2., delta=.3)

    def test_elimination_matches_full_block(self):
        sa = flowing.critical_sigma_a(MED, PRE, L, TAU, 1.)
        med = dict(MED, sigma_a=sa)
        m = mesh.slab_1d(L, 32)
        ph0 = flowing.static_reference_cell_averages(med, PRE, L, TAU, 1., m)['phi0']
        b = -1e-8*ph0
        phi_full, _ = flowing.solve_coupled(m, med, PRE, .7, TAU, 1., source_n=b)
        phi_red = np.asarray(spsolve(flowing.eliminated_neutron_operator(m, med, PRE, .7, TAU, 1.), b))
        np.testing.assert_allclose(phi_full, phi_red, rtol=1e-10)

    def test_multigroup_elimination_matches_full_block(self):
        # 2-G: each family's T_i inversion must couple all groups, not two
        # independent 1-G transport copies (former shape error for G > 1).
        MED2 = dict(D=[1., 2.], v=[2.2e5, 1.1e4], sigma_a=[.011, .015],
                    nu_sigma_f=[.01, .015], u=20.,
                    scatter=[[0., .0005], [.004, 0.]], chi_prompt=[.7, .3])
        PRE2 = [{'beta': [.003, .0035], 'chi': [.4, .6], 'lambda': .0784},
                {'beta': [.0035, .003], 'chi': [.6, .4], 'lambda': .111}]
        m = mesh.slab_1d(L, 32)
        sa = flowing.critical_sigma_a(MED2, PRE2, L, TAU, 1.)
        assert isinstance(sa, tuple)
        med = dict(MED2, sigma_a=sa[1])
        ph0 = flowing.static_reference_cell_averages(med, PRE2, L, TAU, 1., m)['phi0']
        b = np.zeros((2, m.n_cells))
        b[0] = -1e-8*np.real(np.asarray(ph0[0]))
        phi_full, _ = flowing.solve_coupled(m, med, PRE2, .7, TAU, 1., source_n=b)
        phi_red = np.asarray(spsolve(
            flowing.eliminated_neutron_operator(m, med, PRE2, .7, TAU, 1.),
            b.ravel()))
        for g in range(2):
            np.testing.assert_allclose(np.asarray(phi_full[g]),
                                       phi_red[g*m.n_cells:(g+1)*m.n_cells],
                                       rtol=1e-10)

    def test_precursor_conservation(self):
        med = dict(MED, sigma_a=.011)  # subcritical source-driven FV solution
        m = mesh.slab_1d(L, 40)
        phi, C = flowing.solve_coupled(m, med, PRE, 0., TAU, 1., source_n=np.ones(40))
        C = C[0]
        p = PRE[0]
        h = 1.*np.exp(-p['lambda']*TAU)
        dx = m.cell_widths
        lhs = MED['u']*(1.-h)*C[-1] + p['lambda']*np.dot(dx, C)
        rhs = p['beta']*med['nu_sigma_f']*np.dot(dx, phi)
        self.assertAlmostEqual(lhs, rhs, delta=1e-9*max(abs(lhs), abs(rhs)))

    def test_six_family_block_and_elimination(self):
        sa = flowing.critical_sigma_a(MED, SIX, L, TAU, 1.)
        med = dict(MED, sigma_a=sa)
        m = mesh.slab_1d(L, 20)
        ph0 = flowing.static_reference_cell_averages(med, SIX, L, TAU, 1., m)['phi0']
        b = -1e-8*ph0
        phi_full, _ = flowing.solve_coupled(m, med, SIX, .5, TAU, 1., source_n=b)
        phi_red = np.asarray(spsolve(flowing.eliminated_neutron_operator(m, med, SIX, .5, TAU, 1.), b))
        np.testing.assert_allclose(phi_full, phi_red, rtol=1e-9)


class FlowMultiGroupTests(unittest.TestCase):
    def test_decoupled_groups_match_1g(self):
        # No scattering, every prompt fission neutron born in group 0
        # (chi_prompt = [1, 0]) and group 1 non-fissile: no neutron moves
        # between the groups, so the 2-G problem splits into two independent
        # 1-G problems. (With the standard prompt fission spectrum, required
        # since TASK-20261004-01, two fissile groups always couple: the
        # fission of either group is born with the one spectrum. The old
        # in-group fixture had nu_sigma_f = .015 in group 1.)
        g1 = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
        g2 = dict(D=2., v=1.1e5, sigma_a=.02, nu_sigma_f=0., u=20.)
        med2 = dict(D=[1., 2.], v=[2.2e5, 1.1e5], sigma_a=[.01, .02],
                    nu_sigma_f=[.01, 0.], u=20.,
                    scatter=[[0., 0.], [0., 0.]], chi_prompt=[1., 0.])
        pre2 = [{'beta': [.003, 0.], 'chi': [1., 0.], 'lambda': .0784},
                {'beta': [0., .0035], 'chi': [0., 1.], 'lambda': .111}]
        m = mesh.slab_1d(L, 40)
        phi2, C2 = flowing.solve_coupled(m, med2, pre2, 0., TAU, 1., source_n=1.)
        phi1, C1 = flowing.solve_coupled(m, g1,
                                         [{'beta': .003, 'lambda': .0784}],
                                         0., TAU, 1., source_n=1.)
        phi2r, C2r = flowing.solve_coupled(m, g2,
                                          [{'beta': .0035, 'lambda': .111}],
                                          0., TAU, 1., source_n=1.)
        self.assertLess(np.abs(phi2[0]-phi1).max()/np.abs(phi1).max(), 1e-10)
        self.assertLess(np.abs(phi2[1]-phi2r).max()/np.abs(phi2r).max(), 1e-10)

    def test_scattering_convergence(self):
        errs = []
        for n in (40, 80, 160):
            m = mesh.slab_1d(L, n)
            phi, C = flowing.solve_coupled(m, MG_SCAT, MG_PRE, 0., TAU, 1., source_n=1.)
            ref, Cref = flowing.steady_source_cell_averages(MG_SCAT, MG_PRE, L, TAU, 1., m, source_n=1.)
            errs.append((np.linalg.norm(phi[0]-ref[0])/np.linalg.norm(ref[0]),
                         np.linalg.norm(phi[1]-ref[1])/np.linalg.norm(ref[1])))
        self.assertLess(errs[0][0], 1e-3)
        self.assertLess(errs[0][1], 1e-3)
        self.assertAlmostEqual(order(errs[0][0], errs[1][0]), 1., delta=.3)
        self.assertAlmostEqual(order(errs[1][0], errs[2][0]), 1., delta=.3)

    def test_multigroup_criticality(self):
        crit = flowing.critical_sigma_a(MG_CRIT, MG_CRIT_PRE, L, TAU, 1.)
        if not isinstance(crit, tuple):
            self.fail('expected multi-group criticality tuple')
        f, sa = crit
        self.assertGreater(f, .5)
        self.assertLess(f, 1.5)
        self.assertTrue(np.all(np.asarray(sa) > 0.))
        m = mesh.slab_1d(L, 40)
        B = np.asarray(flowing.coupled_block(m, dict(MG_CRIT, sigma_a=sa),
                                             MG_CRIT_PRE, 0., TAU, 1.).todense())
        s = np.linalg.svd(B, compute_uv=False)
        self.assertLess(s.min()/s.max(), 1e-4)

    def test_multigroup_source_driven_convergence(self):
        # Near-critical source-driven solve (well-posed) FV vs expm. The mode
        # is near-flat, so assert accuracy rather than mesh-convergence order.
        crit = flowing.critical_sigma_a(MG_CRIT, MG_CRIT_PRE, L, TAU, 1.)
        assert isinstance(crit, tuple)
        f, sa = crit
        med = dict(MG_CRIT); med['sigma_a'] = list(np.asarray(sa, dtype=float)*1.05)
        errs = []
        for n in (40, 80):
            m = mesh.slab_1d(L, n)
            phi, C = flowing.solve_coupled(m, med, MG_CRIT_PRE, 0., TAU, 1., source_n=1.)
            ref, Cref = flowing.steady_source_cell_averages(med, MG_CRIT_PRE, L, TAU, 1., m, source_n=1.)
            errs.append(np.linalg.norm(np.concatenate([phi[0]-ref[0], phi[1]-ref[1]])/
                                      np.concatenate([ref[0], ref[1]])))
        self.assertLess(errs[0], 1e-2)
        self.assertLessEqual(errs[1], errs[0])


class FlowBoundaryTests(unittest.TestCase):
    _k = np.sqrt(.02)
    _A = (1.0/(0.7105*1.0)) / (np.sqrt(.02)*np.sinh(np.sqrt(.02)*L/2)
                                + (1.0/(0.7105*1.0))*np.cosh(np.sqrt(.02)*L/2))

    def _vac_cavg(self, a, b):
        k, Q = self._k, 1./.02
        I = (np.sinh(k*(b-L/2))-np.sinh(k*(a-L/2)))/k
        return Q*((b-a)-self._A*I)/(b-a)

    def test_vacuum_analytic(self):
        errs = []
        for n in (32, 64, 128):
            m = mesh.slab_1d(L, n)
            pf, _ = flowing.solve_coupled(m, BC_MED, BC_PRE, 0., None, 1.,
                                          source_n=1., left='vacuum', right='vacuum')
            le = m.cell_centers-m.cell_widths/2
            ri = le+m.cell_widths
            en = np.array([self._vac_cavg(a, b) for a, b in zip(le, ri)])
            errs.append(np.abs(pf-en).max()/np.abs(en).max())
        self.assertLess(errs[0], .2)
        self.assertLess(errs[2], .06)
        self.assertAlmostEqual(order(errs[0], errs[1]), 1., delta=.4)

    def test_robin_analytic(self):
        k, Q = np.sqrt(.02), 1./.02
        # Robin BCs as the same 2x2 linear system sympy used to solve, now
        # reduced to np.linalg.solve (sympy is not a declared dependency).
        sL, cL = np.sinh(k*L/2), np.cosh(k*L/2)
        # dp0 - .5*ph0 = 0  ->  c1*(Q*k*sL + .5*Q*cL) + c2*(Q*k*cL - .5*Q*sL) = .5*Q
        # dpL + .25*phL = 0 ->  c1*(-Q*k*sL - .25*Q*cL) + c2*(-Q*k*cL - .25*Q*sL) = -.25*Q
        M = np.array([
            [Q*k*sL + .5*Q*cL,   Q*k*cL - .5*Q*sL],
            [-Q*k*sL - .25*Q*cL, -Q*k*cL - .25*Q*sL]])
        rhs = np.array([.5*Q, -.25*Q])
        c1v, c2v = np.linalg.solve(M, rhs)

        def cavg(a, b):
            Ic = (np.sinh(k*(b-L/2))-np.sinh(k*(a-L/2)))/k
            Is = (-np.cosh(k*(b-L/2))+np.cosh(k*(a-L/2)))/k
            return Q*((b-a)-c1v*Ic+c2v*Is)/(b-a)

        errs = []
        for n in (32, 64, 128):
            m = mesh.slab_1d(L, n)
            pf, _ = flowing.solve_coupled(m, BC_MED, BC_PRE, 0., None, 1.,
                                          source_n=1., left='robin', right='robin',
                                          gamma_left=.5, gamma_right=.25)
            le = m.cell_centers-m.cell_widths/2
            ri = le+m.cell_widths
            en = np.array([cavg(a, b) for a, b in zip(le, ri)])
            errs.append(np.abs(pf-en).max()/np.abs(en).max())
        self.assertLess(errs[0], .1)
        self.assertLess(errs[2], .03)
        self.assertAlmostEqual(order(errs[0], errs[1]), 1., delta=.4)

    def test_vacuum_less_flux_than_reflecting(self):
        m = mesh.slab_1d(L, 32)
        pv, _ = flowing.solve_coupled(m, BC_MED, BC_PRE, 0., None, 1.,
                                      source_n=1., left='vacuum', right='vacuum')
        pr, _ = flowing.solve_coupled(m, BC_MED, BC_PRE, 0., None, 1.,
                                      source_n=1., left='reflecting', right='reflecting')
        # Both fluxes are positive (unit source, subcritical medium); a
        # signed max alone would let a negative garbage pv pass vacuously.
        self.assertGreater(np.real(pv).min(), 0.)
        self.assertGreater(np.real(pr).min(), 0.)
        self.assertLess(np.abs(pv).max(), np.abs(pr).max())  # leakage drains the flux
        self.assertLess(pv[0], pr[0])        # boundary cell most affected


class FlowInterfaceTests(unittest.TestCase):
    def test_material_interface(self):
        # Piecewise D (1 vs 4) with a non-degenerate (sinusoidal) source;
        # per-cell FV with harmonic-mean interface vs expm regions.
        medL = dict(D=1., v=2.2e5, sigma_a=.015, nu_sigma_f=0., u=20.)
        medR = dict(D=4., v=2.2e5, sigma_a=.015, nu_sigma_f=0., u=20.)
        regions = [dict(x0=0., x1=L/2, medium=medL),
                   dict(x0=L/2, x1=L, medium=medR)]
        ks = 2*np.pi/L
        errs = []
        for n in (40, 80, 160):
            m = mesh.slab_1d(L, n)
            Dcells = np.where(np.arange(n) < n//2, 1., 4.)
            src = 0.5 + np.sin(ks*m.cell_centers)
            pf, _ = flowing.solve_coupled_arrays(m, Dcells, 2.2e5, .015, 0.,
                                                 20., BC_PRE, 0., None, 1., source_n=src)
            ref, _ = flowing.steady_source_cell_averages(medL, BC_PRE, L, None, 1., m,
                                                         source_n=.5, source_sin={'0': (1., ks)},
                                                         regions=regions)
            errs.append(np.abs(pf-ref).max()/np.abs(ref).max())
        self.assertLess(errs[0], 2e-3)
        self.assertLess(errs[2], 2e-4)
        self.assertAlmostEqual(order(errs[0], errs[1]), 2., delta=.4)


class FlowLoopLimitTests(unittest.TestCase):
    # Subcritical so the source-driven solve is well-conditioned.
    MED = dict(D=1., v=2.2e5, sigma_a=.011, nu_sigma_f=.01, u=20.)

    def test_zero_loop_time(self):
        m = mesh.slab_1d(L, 40)
        p0, _ = flowing.solve_coupled(m, self.MED, PRE, 0., 0., 1., source_n=1.)
        p9, _ = flowing.solve_coupled(m, self.MED, PRE, 0., 1e-9, 1., source_n=1.)
        self.assertLess(np.abs(p0-p9).max()/np.abs(p0).max(), 1e-6)

    def test_long_loop_time(self):
        m = mesh.slab_1d(L, 40)
        pn, _ = flowing.solve_coupled(m, self.MED, PRE, 0., None, 1., source_n=1.)
        pb, _ = flowing.solve_coupled(m, self.MED, PRE, 0., 1e12, 1., source_n=1.)
        self.assertLess(np.abs(pn-pb).max(), 1e-9)

    def test_open_inlet_matches_expm(self):
        # loop_time_s=None means an open inlet (H=0) on BOTH solvers; the
        # expm reference must match its own tau -> inf limit exactly (a
        # closed-loop h=r reading fails this at machine precision) and the
        # FV block only up to discretization error.
        m = mesh.slab_1d(L, 64)
        ref_none, _ = flowing.steady_source_cell_averages(self.MED, PRE, L, None,
                                                          1., m, source_n=1.)
        ref_open, _ = flowing.steady_source_cell_averages(self.MED, PRE, L, 1e12,
                                                          1., m, source_n=1.)
        np.testing.assert_allclose(ref_none, ref_open, rtol=1e-10)
        pf, _ = flowing.solve_coupled(m, self.MED, PRE, 0., None, 1., source_n=1.)
        self.assertLess(np.abs(pf-ref_none[0]).max()/np.abs(ref_none[0]).max(), 2e-2)

    def test_loop_time_effective(self):
        # Finite loop time must differ from the zero limit (return fraction < 1).
        m = mesh.slab_1d(L, 40)
        pz, _ = flowing.solve_coupled(m, self.MED, PRE, 0., 0., 1., source_n=1.)
        pt, _ = flowing.solve_coupled(m, self.MED, PRE, 0., TAU, 1., source_n=1.)
        self.assertGreater(np.abs(pz-pt).max(), 1e-6*np.abs(pz).max())


class FlowSourceTests(unittest.TestCase):
    def test_manufactured_sinusoidal_source(self):
        # Exact sinusoidal source (expm) vs cell-center-sampled source (FV).
        ks = 2*np.pi/L
        errs = []
        for n in (32, 64, 128):
            m = mesh.slab_1d(L, n)
            ref, _ = flowing.steady_source_cell_averages(MED, PRE, L, TAU, 1., m,
                                                         source_n=.5, source_sin={'0': (1., ks)})
            src = .5 + np.sin(ks*m.cell_centers)
            pf, _ = flowing.solve_coupled(m, MED, PRE, 0., TAU, 1., source_n=src)
            errs.append(np.abs(pf-ref).max()/np.abs(ref).max())
        self.assertLess(errs[0], 1e-2)
        self.assertLess(errs[2], 1e-3)
        self.assertAlmostEqual(order(errs[0], errs[1]), 1., delta=.3)

    def test_nonuniform_source(self):
        errs = []
        for n in (32, 64, 128):
            m = mesh.slab_1d(L, n)
            src = 1. + .5*np.cos(2*np.pi*m.cell_centers/L)
            pf, _ = flowing.solve_coupled(m, MED, PRE, 0., TAU, 1., source_n=src)
            ref, _ = flowing.steady_source_cell_averages(MED, PRE, L, TAU, 1., m,
                                                         source_n=src)
            self.assertGreater(np.real(ref).min(), 0.)  # positive flux
            errs.append(np.abs(pf-ref).max()/np.abs(ref).max())
        self.assertLess(errs[0], 1e-2)
        self.assertLess(errs[2], 2e-3)
        self.assertAlmostEqual(order(errs[0], errs[1]), 1., delta=.3)
        # Per-cell uniform source must reproduce the scalar (composite) path.
        m = mesh.slab_1d(L, 64)
        ref_u, _ = flowing.steady_source_cell_averages(MED, PRE, L, TAU, 1., m, source_n=1.)
        ref_pc, _ = flowing.steady_source_cell_averages(MED, PRE, L, TAU, 1., m,
                                                        source_n=np.ones(m.n_cells))
        np.testing.assert_allclose(ref_u, ref_pc, rtol=1e-8)


if __name__ == '__main__':
    unittest.main()
