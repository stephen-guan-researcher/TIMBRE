import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


class FrozenProbeTests(unittest.TestCase):
    def test_real_forward_restores_full_configuration_and_preserves_weights(self):
        path = HERE / 'evaluate_frozen_probes.py'
        self.assertTrue(path.exists(), 'frozen inference probe is missing')
        spec = importlib.util.spec_from_file_location('frozen_probes', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import torch
        from tests.test_fixed_evidence_one_shot import OneShotTests
        from tests.test_chronos2_patch_text_fusion import backbone
        from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
        from timeline_v2.fixed_evidence.one_shot import DevelopmentData
        from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster, ModelConfig
        from timeline_v2.fixed_evidence.cache import encode_numeric, _weights_hash
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            data = DevelopmentData(**OneShotTests().components(Path(d)))
            base = Chronos2PatchTextFusion(backbone().eval(), text_dim=4, width=8, heads=2)
            base.fixed_evidence_identity = dict(data.numeric)
            model = FixedEvidenceForecaster(base, ModelConfig(arm='FULL', text_dim=4, score_dim=2,
                                                             width=8, heads=2, u_dim=4)).eval()
            e = data.evidence('a:1')
            cache = encode_numeric(base, e)
            before = _weights_hash(model)
            original_arm, original_config = dict(model.arm), model.config
            result = module.probe_forward(model, e, cache, 'NO_C')
            self.assertEqual(result.diagnostics['arm'], 'NO_C')
            self.assertFalse(result.diagnostics['advice_loss_enabled'])
            self.assertEqual(model.arm, original_arm)
            self.assertEqual(model.config, original_config)
            self.assertEqual(_weights_hash(model), before)
            self.assertFalse(result.quantiles.requires_grad)


if __name__ == '__main__':
    unittest.main()
