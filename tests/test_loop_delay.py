"""Recirculation loop delay-line verification.

The loop gain h = r*exp(-(lambda+i*omega)*tau) enters the coupled block as a
rank-1 boundary update, so for one precursor family the response G(h) is
EXACTLY a Moebius function (a + b*h)/(1 + c*h). Three solves at one tau
therefore determine G at every other tau: if the solver carried any other tau
convention (missing i*omega, sign flip, inverse time), the prediction would
miss. This pins the exp(-(lambda+i*omega)*tau_loop) phase signature at the
system level, beyond the loop_transfer unit checks.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from msrnoise import detector, flowing, mesh as mesh_mod, transport

AVAILABLE = all(importlib.util.find_spec(x) is not None
                for x in ('jsonschema', 'referencing'))
if AVAILABLE:
    from msrnoise import config
    from msrnoise.workflows import run_case
ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/'configs/cases/t1_loop_delay_1g.yaml'

MED = dict(D=1., v=2.2e5, sigma_a=.011, nu_sigma_f=.01, u=20.)
PRE = [{'beta': .0064, 'lambda': .0784}]
L, TAU = 100., 8.
DET = {'type': 'uniform', 'normalization': 'volume_average'}


class LoopTransferTests(unittest.TestCase):
    def test_flat_magnitude_linear_phase(self):
        tau, r = 8., 1.
        omega = np.linspace(0., 20., 41)
        h = np.array([transport.loop_transfer(w, PRE[0]['lambda'], tau, r)
                      for w in omega])
        np.testing.assert_allclose(np.abs(h), r*np.exp(-PRE[0]['lambda']*tau),
                                   rtol=1e-15)
        # angle(H) + omega*tau must vanish mod 2*pi
        residual = np.angle(h*np.exp(1j*omega*tau))
        self.assertLess(np.abs(residual).max(), 1e-15)


class DelaySignatureTests(unittest.TestCase):
    def _response(self, med, m, phi0, w, tau, r):
        x = flowing.solve_coupled(m, med, PRE, w, tau, r, source_n=-phi0)
        return detector.project(DET, np.asarray(x[0]), m)

    def test_mobius_delay_signature(self):
        m = mesh_mod.slab_1d(L, 128)
        sa = flowing.critical_sigma_a(dict(MED, sigma_a=.01), PRE, L, None, 1.)
        med = dict(MED, sigma_a=sa)
        phi0 = np.real(flowing.static_reference_cell_averages(med, PRE, L, None,
                                                              1., m)['phi0'])
        w = 1.0
        hs, gs = [0.0+0j], [self._response(med, m, phi0, w, TAU, 0.)]
        for r in (0.3, 0.8):
            hs.append(r*np.exp(-(PRE[0]['lambda']+1j*w)*TAU))
            gs.append(self._response(med, m, phi0, w, TAU, r))
        A = np.array([[1., h, -g*h] for h, g in zip(hs, gs)], dtype=complex)
        a, b, c = np.linalg.solve(A, np.array(gs, dtype=complex))
        for tv, rv in ((40., .5), (2.5, 1.), (TAU, 1.)):
            hstar = rv*np.exp(-(PRE[0]['lambda']+1j*w)*tv)
            pred = (a + b*hstar)/(1. + c*hstar)
            act = self._response(med, m, phi0, w, tv, rv)
            self.assertLess(abs(pred-act)/abs(act), 1e-9)

    def test_expm_zero_loop_continuity(self):
        # expm side of test_zero_loop_time: tau=0 recirculation is continuous
        # in the loop time on the reference side too.
        m = mesh_mod.slab_1d(L, 40)
        at_zero, _ = flowing.steady_source_cell_averages(MED, PRE, L, 0., 1., m,
                                                    source_n=1.)
        near_zero, _ = flowing.steady_source_cell_averages(MED, PRE, L, 1e-9, 1., m,
                                                    source_n=1.)
        self.assertLess(np.abs(at_zero-near_zero).max()/np.abs(at_zero).max(), 1e-8)


@unittest.skipUnless(AVAILABLE, 'jsonschema/referencing unavailable; install declared dependencies')
class DelayCaseGateTests(unittest.TestCase):
    def test_gate_and_manifest(self):
        r = run_case.run(CASE)
        self.assertTrue(run_case.gate_passed(r))
        self.assertEqual(r['case']['flowing']['config']['loop_time_s'], 40.)
        self.assertLess(abs(r['critical_sigma_a']-0.009947788186884)/0.009947788186884, 1e-9)
        with tempfile.TemporaryDirectory() as d:
            manifest = run_case.write_outputs(r, d)
            data = json.loads(manifest.read_text())
            self.assertEqual(data['case_type'], 'flowing')
            self.assertEqual(data['flowing']['loop_time_s'], 40.)
            self.assertTrue(data['verification_passed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
