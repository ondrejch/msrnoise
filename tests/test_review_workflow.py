"""Schema/artifact checks; explicitly skipped if declared dependencies absent."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

AVAILABLE=all(importlib.util.find_spec(x) is not None for x in ('jsonschema','referencing'))
if AVAILABLE:
    from msrnoise import config
    from msrnoise.workflows import run_case
ROOT=Path(__file__).resolve().parents[1]
CASE=ROOT/'configs/cases/t1_infinite_medium_1g.yaml'

@unittest.skipUnless(AVAILABLE,'jsonschema/referencing unavailable; install declared dependencies')
class WorkflowReviewTests(unittest.TestCase):
    def test_case_and_full_hash(self):
        c=config.load_case(CASE)
        self.assertEqual(len(c['sha256']),64)
        self.assertEqual(config.config_hash(c['resolved_config']),c['sha256'])

    def test_nonfinite_and_duplicate_yaml(self):
        with self.assertRaises(config.ConfigError): config.config_hash({'x':float('nan')})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.yaml'; p.write_text('x: 1\nx: 2\n')
            with self.assertRaises(config.ConfigError): config.load_yaml(p)

    def test_bad_frequency_and_total_beta(self):
        c=config.load_case(CASE)
        bad=copy.deepcopy(c['noise_case']['config']); bad['frequency']['min']=1e4
        with self.assertRaises(config.ConfigError): config.validate(bad,'noise_case')
        mat=copy.deepcopy(c['material']['config']); mat['precursors']=[{'beta':.6,'lambda':.1}]*2
        with self.assertRaises(config.ConfigError): config.validate(mat,'material_set')

    def test_units_and_flow_rejection(self):
        mat=copy.deepcopy(config.load_case(CASE)['material']['config'])
        mat['units'].pop('beta')
        with self.assertRaises(config.ConfigError): config.validate(mat,'material_set')
        # u > 0 is allowed by the material schema but rejected for a stagnant
        # case at load time; a flowing section unlocks it.
        import yaml
        flow_mat=copy.deepcopy(config.load_case(CASE)['material']['config'])
        c=config.load_yaml(CASE)
        for key in ('material','geometry','detector'):
            c[key]=str((CASE.parent/c[key]).resolve())
        with tempfile.TemporaryDirectory() as d:
            mp=Path(d)/'flow_mat.yaml'; cp=Path(d)/'case.yaml'
            flow_mat['medium']['u']=1.; flow_mat['name']='u1'
            mp.write_text(yaml.safe_dump(flow_mat))
            c['material']=str(mp); cp.write_text(yaml.safe_dump(c))
            with self.assertRaises(config.ConfigError): config.load_case(cp)
            c['flowing']={'loop_time_s':8.,'return_fraction':1.}
            flow_mat['medium']['u']=20.
            mp.write_text(yaml.safe_dump(flow_mat)); cp.write_text(yaml.safe_dump(c))
            loaded=config.load_case(cp)
            self.assertEqual(loaded['flowing']['config']['return_fraction'],1.)

    def test_workflow_and_artifact_provenance(self):
        r=run_case.run(CASE)
        self.assertTrue(run_case.gate_passed(r))
        with tempfile.TemporaryDirectory() as d:
            manifest=run_case.write_outputs(r,d)
            data=json.loads(manifest.read_text())
            self.assertTrue(data['verification_passed'])
            with np.load(Path(d)/'transfer_function.npz',allow_pickle=False) as a:
                self.assertEqual(str(a['case_sha256']),r['case']['sha256'])
                self.assertIn('backward_error',a)
            import hashlib
            for name,digest in data['artifacts_sha256'].items():
                self.assertEqual(hashlib.sha256((Path(d)/name).read_bytes()).hexdigest(),digest)
            with self.assertRaises(FileExistsError): run_case.write_outputs(r,d)

    def test_cli_failing_gate_returns_one(self):
        c=config.load_yaml(CASE)
        for key in ('material','geometry','detector'):
            c[key]=str((CASE.parent/c[key]).resolve())
        c['verification']={'rtol':1e-30,'max_backward_error':1e-30}
        import yaml
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'case.yaml'; p.write_text(yaml.safe_dump(c))
            self.assertEqual(run_case.main([str(p),'--output-dir',str(Path(d)/'run')]),1)

    def test_cli_success_returns_zero(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run_case.main([str(CASE),'--output-dir',d]),0)

if __name__=='__main__': unittest.main(verbosity=2)
