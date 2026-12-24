"""T1 ladder rung 3: 2-G semi-analytical (multiple-shooting) reference.

Cross-verification triangle at machine precision (shooting vs flowing expm,
REVIEW.md 5.3 std conventions J = -D phi' vs the flowing J = +D phi' state),
FV discretization checks against both, and the multi-group critical dynamic
reference (whose phi_g component extraction and fundamental-mode root
selection are only pinned by these comparisons).
"""
import unittest
import numpy as np
from msrnoise import flowing, shooting
from msrnoise import mesh as mesh_mod

L, TAU, U = 100., 8., 20.
MED1 = dict(D=1., v=2.2e5, sigma_a=.011, nu_sigma_f=.01, u=U)
PRE1 = [{'beta': .0064, 'lambda': .0784}]
# chi_prompt: the prompt fission spectrum (required for G >= 2,
# TASK-20261004-01), every prompt fission neutron born fast. MG is
# subcritical (critical sigma_a scale 0.926; sigma_a = 1.6 x MGC's, whose
# critical scale is 1.48: the old in-group .0065/.024 would be supercritical).
MG = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.008, .0304],
          nu_sigma_f=[.01, .01], u=U, scatter=[[0., .0005], [.004, 0.]],
          chi_prompt=[1., 0.])
MGP = [{'beta': [.0064, .0064], 'chi': [.4, .6], 'lambda': .0784}]
MGC = dict(D=[1., 4.], v=[2.2e5, 1.1e4], sigma_a=[.005, .019],
           nu_sigma_f=[.01, .01], u=U, scatter=[[0., .0005], [.004, 0.]],
           chi_prompt=[1., 0.])
SRC2 = np.array([1., .3])


def order(e1, e2):
    return float(np.real(np.log2(e1/e2)))


class ShootingVsExpmTests(unittest.TestCase):
    """Both are exact solutions of the same BVP in different conventions."""

    def test_steady_1g_2g(self):
        m = mesh_mod.slab_1d(L, 64)
        sh = shooting.harmonic_source_cell_averages(MED1, PRE1, L, m, 0., TAU, 1., 1.)
        ex, _ = flowing.steady_source_cell_averages(MED1, PRE1, L, TAU, 1., m, source_n=1.)
        self.assertLess(np.abs(sh[0]-ex).max()/np.abs(ex).max(), 1e-10)
        m2 = mesh_mod.slab_1d(L, 64)
        sh2 = shooting.harmonic_source_cell_averages(MG, MGP, L, m2, 0., TAU, 1., SRC2)
        ex2, _ = flowing.steady_source_cell_averages(MG, MGP, L, TAU, 1., m2, source_n=SRC2)
        for g in (0, 1):
            self.assertLess(np.abs(sh2[g]-ex2[g]).max()/np.abs(ex2[g]).max(), 1e-10)

    def test_harmonic_1g_2g(self):
        w = 0.7
        m = mesh_mod.slab_1d(L, 64)
        sh = shooting.harmonic_source_cell_averages(MED1, PRE1, L, m, w, TAU, 1., 1.)
        ex, _ = flowing.steady_source_cell_averages(MED1, PRE1, L, TAU, 1., m,
                                                    source_n=1., omega=w)
        self.assertLess(np.abs(sh[0]-ex).max()/np.abs(ex).max(), 1e-10)
        m2 = mesh_mod.slab_1d(L, 64)
        sh2 = shooting.harmonic_source_cell_averages(MG, MGP, L, m2, w, TAU, 1., SRC2)
        ex2, _ = flowing.steady_source_cell_averages(MG, MGP, L, TAU, 1., m2,
                                                     source_n=SRC2, omega=w)
        for g in (0, 1):
            self.assertLess(np.abs(sh2[g]-ex2[g]).max()/np.abs(ex2[g]).max(), 1e-10)

    def test_segment_count_independence(self):
        m2 = mesh_mod.slab_1d(L, 64)
        base = shooting.harmonic_source_cell_averages(MG, MGP, L, m2, 0., TAU, 1., SRC2)
        for nseg in (4, 8, 21):
            alt = shooting.harmonic_source_cell_averages(MG, MGP, L, m2, 0., TAU,
                                                         1., SRC2, n_segments=nseg)
            self.assertLess(np.abs(alt[0]-base[0]).max()/np.abs(base[0]).max(), 1e-10)
            self.assertLess(np.abs(alt[1]-base[1]).max()/np.abs(base[1]).max(), 1e-10)


class ShootingVsFvTests(unittest.TestCase):
    def test_harmonic_2g_upwind_convergence(self):
        w = 0.7
        errs = []
        for n in (40, 80, 160):
            m = mesh_mod.slab_1d(L, n)
            fv, _ = flowing.solve_coupled(m, MG, MGP, w, TAU, 1., source_n=SRC2)
            sh = shooting.harmonic_source_cell_averages(MG, MGP, L, m, w, TAU, 1., SRC2)
            errs.append(max(np.abs(fv[g]-sh[g]).max()/np.abs(sh[g]).max()
                            for g in (0, 1)))
        self.assertLess(errs[0], 1e-3)
        self.assertAlmostEqual(order(errs[0], errs[1]), 1., delta=.3)
        self.assertAlmostEqual(order(errs[1], errs[2]), 1., delta=.3)

    def test_multigroup_critical_dynamic_reference(self):
        # The 2-G absorption-forcing reference about the critical state: pins
        # the fundamental-root selection (positive phi0 profile) and the
        # phi_g component extraction in harmonic_reference (which returned
        # the fast CURRENT for group 1 before the fix).
        crit = flowing.critical_sigma_a(MGC, MGP, L, TAU, 1.)
        assert isinstance(crit, tuple)
        f, sa = crit
        self.assertGreater(f, 1.)  # fundamental root of this medium
        med = dict(MGC, sigma_a=sa)
        errs = []
        for n in (64, 128):
            m = mesh_mod.slab_1d(L, n)
            st = flowing.static_reference_cell_averages(med, MGP, L, TAU, 1., m)
            phi0 = [np.real(np.asarray(x)) for x in st['phi0']]
            for p in phi0:
                self.assertGreater(p.min(), 0.)  # positive fundamental mode
            q = np.zeros((2, n), dtype=complex)
            q[0] = -1e-8*phi0[0]
            fv, _ = flowing.solve_coupled(m, med, MGP, .7, TAU, 1., source_n=q)
            ref = flowing.harmonic_reference_cell_averages(MGC, MGP, m, .7, TAU,
                                                           1., 1e-8)
            ref = [np.asarray(r) for r in np.atleast_1d(ref)]
            errs.append(max(np.abs(fv[g]-ref[g]).max()/np.abs(ref[g]).max()
                            for g in (0, 1)))
        self.assertLess(errs[0], 3e-3)
        self.assertLessEqual(errs[1], errs[0])  # near-flat mode: accuracy, not order


class SegmentsAndRegionsTests(unittest.TestCase):
    """REV-d32f9e2-200: 50 cells of 2 cm. The default is 8 segments of 7, 7 and six times 6
    cells, with ends at 14, 28, 40, 52, 64, 76, 88 and 100 cm."""
    CELL = 'mesh cells must align with region boundaries'

    @staticmethod
    def solve(*faces, n_segments=None):
        other = dict(MED1, D=1.6, sigma_a=.02, nu_sigma_f=.004)
        x = (0., *faces, L)
        reg = [dict(x0=a, x1=b, medium=(MED1, other)[k % 2])
               for k, (a, b) in enumerate(zip(x[:-1], x[1:]))]
        m = mesh_mod.slab_1d(L, 50)
        sh = shooting.harmonic_source_cell_averages(MED1, PRE1, L, m, .7, TAU, 1., 1.,
                                                    regions=reg, n_segments=n_segments)
        ex, _ = flowing.steady_source_cell_averages(MED1, PRE1, L, TAU, 1., m, source_n=1.,
                                                    regions=reg, omega=.7)
        return np.abs(sh[0]-ex).max()/np.abs(ex).max()

    def message(self, *faces, n_segments=None):
        with self.assertRaises(ValueError) as c:
            self.solve(*faces, n_segments=n_segments)
        return str(c.exception)

    def test_a_segment_across_a_region_face_names_the_segments(self):
        for given, used in ((None, 8), (4, 4), (2, 2), (7, 7)):
            msg = self.message(60., n_segments=given)
            self.assertIn('segment crosses a region boundary', msg)
            self.assertIn(f'n_segments = {used};', msg)
            self.assertIn('pass n_segments', msg)
            self.assertIn('mesh.n_cells = 50 always works', msg)
            self.assertNotIn(self.CELL, msg)

    def test_the_advice_works(self):
        for ns in (5, 10, 25, 50):
            self.assertLess(self.solve(60., n_segments=ns), 1e-9)
        self.assertLess(self.solve(40.), 1e-9)      # a face on a default segment end
        self.assertLess(self.solve(10., 60., n_segments=50), 1e-9)

    def test_a_cell_across_a_region_face_keeps_the_message(self):
        for ns in (None, 4, 50):
            self.assertEqual(self.message(61., n_segments=ns), self.CELL)

    def test_a_misaligned_cell_anywhere_keeps_the_message(self):
        # the first segment (0 to 14 cm) crosses 10 cm, where the cells do align; more segments
        # do not help, since a cell crosses 61 cm
        for ns in (None, 4, 50):
            self.assertEqual(self.message(10., 61., n_segments=ns), self.CELL)
            self.assertEqual(self.message(11., 60., n_segments=ns), self.CELL)

    def test_cells_align_within_the_segments_tolerance(self):
        for d in (5e-10, -5e-10):                   # the 1e-9 cm of the segment rule
            self.assertIn('segment crosses', self.message(60.+d))
            self.assertLess(self.solve(60.+d, n_segments=50), 1e-6)
        for d in (5e-9, -5e-9):
            self.assertEqual(self.message(60.+d), self.CELL)
            self.assertEqual(self.message(60.+d, n_segments=50), self.CELL)


if __name__ == '__main__':
    unittest.main(verbosity=2)
