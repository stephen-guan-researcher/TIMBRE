"""Bounded ordinary-fusion control: real toy training and saved-output checks."""
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


class OrdinaryControlTests(unittest.TestCase):
    def test_real_training_uses_ordinary_arm_and_preserves_upstream(self):
        path = HERE / 'ordinary_one_shot.py'
        self.assertTrue(path.exists(), 'isolated ordinary-fusion runner is missing')
        spec = importlib.util.spec_from_file_location('ordinary_control', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import torch
        from tests.test_fixed_evidence_one_shot import OneShotTests
        from tests.test_chronos2_patch_text_fusion import backbone
        from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
        from timeline_v2.fixed_evidence.cache import _weights_hash
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = module.DevelopmentData(**OneShotTests().components(root))
            base = Chronos2PatchTextFusion(backbone().eval(), text_dim=4, width=8, heads=2)
            base.fixed_evidence_identity = dict(data.numeric)
            before = _weights_hash(base.backbone)
            config = dict(seed=17, epochs=1, batch_size=1, lr=1e-4, weight_decay=.01,
                          width=8, heads=2, u_dim=4, device='cpu', token_budget=16)
            result = module.run_once(data, base, config, root / 'run')
            run = json.loads((root / 'run/RUN.json').read_text())
            self.assertEqual(run['model_config']['arm'], 'ORDINARY_ESM')
            self.assertEqual(result['train_records_seen'], len(data.ids('FIT')))
            self.assertEqual(result['tune_records'], len(data.ids('TUNE')))
            self.assertTrue(result['trainable_weights_changed'])
            self.assertEqual(_weights_hash(base.backbone), before)
            self.assertFalse(result['final_test_read'])
            self.assertTrue((root / 'run/ordinary/PREDICTIONS.jsonl').exists())
            for row in result['comparison'].values():
                self.assertIn('ordinary', row)
                self.assertNotIn('full', row)
            self.assertNotEqual(module._implementation_hash(), module._core_implementation_hash())
            verified = subprocess.run([sys.executable, str(HERE / 'verify_ordinary.py'),
                                       '--output', str(root / 'run'), '--write'],
                                      capture_output=True, text=True)
            self.assertEqual(verified.returncode, 0, verified.stderr[-1200:])
            self.assertIn('ordinary_mae', (root / 'run/MAIN_RESULTS.csv').read_text().splitlines()[0])


if __name__ == '__main__':
    unittest.main()
