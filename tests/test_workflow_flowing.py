"""WP1 gate: flowing-fuel case workflow (FV sweep vs expm reference)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

AVAILABLE = all(importlib.util.find_spec(x) is not None
                for x in ('jsonschema', 'referencing'))
if AVAILABLE:
    from msrnoise import config
    from msrnoise.workflows import run_case
ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/'configs/cases/t1_flowing_slab_1g.yaml'
CASE_2G = ROOT/'configs/cases/t1_flowing_slab_2g.yaml'
STAGNANT = ROOT/'configs/cases/t1_infinite_medium_1g.yaml'


@unittest.skipUnless(AVAILABLE, 'jsonschema/referencing unavailable; install declared dependencies')
class FlowingWorkflowTests(unittest.TestCase):
    def test_case_load_and_hashes(self):
        c = config.load_case(CASE)
        self.assertEqual(c['flowing']['config'],
                         {'loop_time_s': 8., 'return_fraction': 1.})
        self.assertIn('flowing', c['resolved_config'])
        self.assertEqual(config.config_hash(c['resolved_config']), c['sha256'])
        # Backward compatibility: the stagnant case carries no flowing section.
        s = config.load_case(STAGNANT)
        self.assertNotIn('flowing', s['resolved_config'])
        self.assertNotIn('flowing', s)

    def test_gate_and_artifacts(self):
        r = run_case.run(CASE)
        self.assertTrue(run_case.gate_passed(r))
        self.assertGreater(r['critical_sigma_a'], 0.)
        self.assertLess(abs(r['critical_sigma_a']-0.009961)/0.009961, 1e-3)
        self.assertLess(r['max_rel_err'], 1e-1)  # sanity below the gate rtol
        with tempfile.TemporaryDirectory() as d:
            manifest = run_case.write_outputs(r, d)
            data = json.loads(manifest.read_text())
            self.assertEqual(data['case_type'], 'flowing')
            self.assertTrue(data['verification_passed'])
            self.assertIn('flowing', data)
            self.assertGreater(data['flowing']['critical_sigma_a'], 0.)
            with np.load(Path(d)/'transfer_function.npz', allow_pickle=False) as a:
                self.assertEqual(str(a['case_sha256']), r['case']['sha256'])
                self.assertIn('backward_error', a)
                self.assertEqual(a['transfer_phi'].shape[0], data['n_omega'])

    def test_cli_success_returns_zero(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run_case.main([str(CASE), '--output-dir', d]), 0)

    def test_two_group_case_gate_and_artifacts(self):
        c = config.load_case(CASE_2G)
        self.assertEqual(c['material']['config']['groups'], 2)
        # The physically ordered toy medium (TASK-20261004-01): removal
        # 0 -> 1 only (no upscatter), every prompt fission neutron born fast.
        medium = c['material']['config']['medium']
        self.assertEqual(medium['scatter'], [[0., 0.], [8.3e-3, 0.]])
        self.assertEqual(medium['chi_prompt'], [1., 0.])
        r = run_case.run(CASE_2G)
        self.assertTrue(run_case.gate_passed(r))
        self.assertEqual(len(r['critical_sigma_a']), 2)
        # Critical scale (sigma_a = f*[2e-3, 1.73e-2]): the planner pre-check
        # 1.0307997 to 1e-8 (measured 3.3e-9); the decimal transfer-matrix
        # truth 1.0307996965943870 is the arbiter (test_chi_prompt).
        f = r['critical_sigma_a'][0]/medium['sigma_a'][0]
        self.assertLess(abs(f/1.0307997-1.), 1e-8)
        self.assertLess(abs(r['critical_sigma_a'][1]/(medium['sigma_a'][1]*f)-1.), 1e-15)
        phi0 = np.asarray(r['phi0'])
        self.assertEqual(phi0.shape, (2, r['mesh'].n_cells))
        self.assertTrue((phi0 > 0).all())  # positive fundamental mode
        self.assertEqual(r['transfer_phi'].shape[-1], r['mesh'].n_cells)
        # The fast-only forcing is a real acceptance: the matched FV/expm
        # operators agree within the upwind band (~5e-3 at this mesh). The
        # old all-group source produced a spurious ~1.2e-2.
        self.assertLess(r['max_rel_err'], 1e-2)
        # The gate covers every group (TASK-20261002-01 M8; measured on the
        # TASK-20261004-01 medium 5.63e-3 in both groups, before it on the
        # in-group medium fast 4.58e-3, thermal 4.59e-3): max_rel_err is the
        # maximum over groups,
        # group 0 is the fast (perturbed-group) transfer function.
        by_group = r['relative_error_by_group']
        self.assertEqual(by_group.shape, (r['omega'].size, 2))
        np.testing.assert_array_equal(by_group[:, 0], r['relative_error'])
        np.testing.assert_array_equal(r['g_num_by_group'][:, 0], r['g_num'])
        np.testing.assert_array_equal(r['g_exact_by_group'][:, 0], r['g_exact'])
        self.assertEqual(r['max_rel_err'], float(by_group.max()))
        self.assertLess(float(by_group[:, 1].max()), 1e-2)
        with tempfile.TemporaryDirectory() as d:
            manifest = run_case.write_outputs(r, d)
            data = json.loads(manifest.read_text())
            self.assertEqual(data['case_type'], 'flowing')
            self.assertTrue(data['verification_passed'])
            self.assertEqual(len(data['flowing']['critical_sigma_a']), 2)
            self.assertEqual(data['flowing']['max_rel_err_by_group'],
                             [float(v) for v in by_group.max(axis=0)])
            self.assertEqual(data['max_rel_err'],
                             max(data['flowing']['max_rel_err_by_group']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
