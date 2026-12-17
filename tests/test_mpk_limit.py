"""T1 ladder rung 5: modified point kinetics (MPK) limiting comparison.

Proposal O1 uses MPK only as a limiting check, never as the primary model:

- Stagnant limit (u -> 0): the flowing FV machinery at sigma_a = nu_sigma_f
  (exactly critical for the uniform zero-leakage mode) must reproduce the
  zero-power point-kinetics closed form G = -phi0/(s[1/v + nu_sf sum_i
  beta_i/(lambda_i+s)]) across the band, to near machine precision (the
  uniform mode is exact in the FV discretization, as in the seed case).
- Prompt high-frequency limit: for omega >> lambda, 1/tau the precursors
  cannot respond and every solver (FV, expm reference, shooting) must
  approach G -> -phi0 v/(i*omega) with the O(1/omega) deviation scaling.
"""
import unittest
import numpy as np
from msrnoise import analytical, detector, flowing, shooting
from msrnoise import mesh as mesh_mod

L, TAU = 100., 8.
DET = {'type': 'uniform', 'normalization': 'volume_average'}
SIX = [dict(beta=b, **{'lambda': l}) for b, l in zip(
    [.000215, .001424, .001274, .002568, .000748, .000273],
    [.0124, .0305, .111, .301, 1.14, 3.01])]
MED_STAG = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=1e-9)
MED_FLOW = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)


class StagnantLimitTests(unittest.TestCase):
    def test_stagnant_limit_matches_point_kinetics(self):
        m = mesh_mod.slab_1d(L, 64)
        phi0 = np.ones(64)  # uniform critical mode, arbitrary normalization
        omega = np.geomspace(1e-4, 1e3, 25)
        gk = analytical.g_uniform_1g(omega, 1.0, MED_STAG['v'],
                                     MED_STAG['nu_sigma_f'], SIX)
        errs = np.empty(omega.size)
        for k, w in enumerate(omega):
            x, _ = flowing.solve_coupled(m, MED_STAG, SIX, w, TAU, 1.,
                                         source_n=-phi0)
            g = detector.project(DET, np.asarray(x), m)
            errs[k] = abs(g-gk[k])/abs(gk[k])
        self.assertLess(errs.max(), 1e-6)


class PromptLimitTests(unittest.TestCase):
    def test_prompt_high_frequency_limit(self):
        m = mesh_mod.slab_1d(L, 64)
        sa = flowing.critical_sigma_a(MED_FLOW, SIX[:1], L, TAU, 1.)
        med = dict(MED_FLOW, sigma_a=sa)
        phi0 = np.real(flowing.static_reference_cell_averages(
            med, SIX[:1], L, TAU, 1., m)['phi0'])
        pbar = detector.project(DET, phi0, m)
        for w, tol in ((1e3, 1e-3), (1e4, 5e-4)):
            asymp = -pbar*med['v']/(1j*w)
            x, _ = flowing.solve_coupled(m, med, SIX[:1], w, TAU, 1.,
                                         source_n=-phi0)
            g_fv = detector.project(DET, np.asarray(x), m)
            self.assertLess(abs(g_fv/asymp-1), tol)
            self.assertLess(abs(np.angle(g_fv/asymp)), tol)
            ref = np.asarray(flowing.harmonic_reference_cell_averages(
                med, SIX[:1], m, w, TAU, 1., 1.))
            g_ref = detector.project(DET, ref, m)
            self.assertLess(abs(g_ref/asymp-1), tol)
            self.assertLess(abs(np.angle(g_ref/asymp)), tol)
            sh = shooting.harmonic_source_cell_averages(
                med, SIX[:1], L, m, w, TAU, 1., -phi0)
            g_sh = detector.project(DET, np.asarray(sh[0]), m)
            self.assertLess(abs(g_sh/asymp-1), tol)
            self.assertLess(abs(np.angle(g_sh/asymp)), tol)

    def test_asymptote_scales_as_one_over_omega(self):
        m = mesh_mod.slab_1d(L, 64)
        sa = flowing.critical_sigma_a(MED_FLOW, SIX[:1], L, TAU, 1.)
        med = dict(MED_FLOW, sigma_a=sa)
        phi0 = np.real(flowing.static_reference_cell_averages(
            med, SIX[:1], L, TAU, 1., m)['phi0'])
        pbar = detector.project(DET, phi0, m)
        devs = []
        for w in (1e3, 2e3):
            x, _ = flowing.solve_coupled(m, med, SIX[:1], w, TAU, 1.,
                                         source_n=-phi0)
            g = detector.project(DET, np.asarray(x), m)
            devs.append(abs(g/(-pbar*med['v']/(1j*w))-1))
        rate = np.log2(devs[0]/devs[1])
        self.assertLess(abs(rate-1.), .1)  # O(1/omega) deviation scaling


if __name__ == '__main__':
    unittest.main(verbosity=2)
