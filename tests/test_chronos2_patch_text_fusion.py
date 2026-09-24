"""Forecasting contracts for text fusion immediately before the native C2 head."""
import tempfile
import unittest
from pathlib import Path

import torch
from chronos.chronos2.config import Chronos2CoreConfig
from chronos.chronos2.model import Chronos2Model

from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion


def backbone():
    torch.manual_seed(8)
    config = Chronos2CoreConfig(
        d_model=32, d_ff=64, d_kv=16, num_heads=2, num_layers=2,
        dropout_rate=.1, vocab_size=2, reg_token_id=1,
        chronos_config=dict(context_length=64, input_patch_size=16,
            input_patch_stride=16, output_patch_size=16, max_output_patches=4,
            quantiles=[.1, .5, .9], time_encoding_scale=64,
            use_arcsinh=True, use_reg_token=True))
    return Chronos2Model(config).eval()


class PatchFusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(10)
        self.x = torch.randn(2, 32)
        self.x[0, 3:6] = float('nan')
        self.y = torch.randn(2, 21)
        self.text = torch.randn(2, 5, 12)
        self.mask = torch.tensor([[True]*5, [False, True, True, False, True]])
        self.groups = torch.arange(2)

    def model(self):
        return Chronos2PatchTextFusion(backbone(), text_dim=12, width=8, heads=2)

    def call(self, model, **kwargs):
        return model(context=self.x, group_ids=self.groups, num_output_patches=2,
                     text_embeddings=self.text, text_mask=self.mask, **kwargs)

    def test_zero_initialization_matches_native_predictions_and_loss(self):
        # Compare the same frozen native execution path. Changing requires_grad
        # flags can select a different upstream kernel with one-ULP differences.
        base = backbone().requires_grad_(False)
        expected = base(context=self.x, group_ids=self.groups, num_output_patches=2,
                        future_target=self.y)
        model = Chronos2PatchTextFusion(base, text_dim=12, width=8, heads=2).train()
        self.assertFalse(model.backbone.training)
        actual = self.call(model, future_target=self.y)
        torch.testing.assert_close(actual.quantile_preds, expected.quantile_preds, rtol=0, atol=0)
        torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)

    def test_cached_prediction_matches_forward_and_targets_never_condition_prediction(self):
        model = self.model()
        cache = model.encode_numeric(self.x, group_ids=self.groups, num_output_patches=2)
        self.assertTrue(all(not t.requires_grad for t in cache.values() if torch.is_tensor(t)))
        a = model.predict_from_cache(cache, self.text, self.mask, future_target=self.y)
        b = self.call(model, future_target=self.y + 1000)
        torch.testing.assert_close(a.quantile_preds, b.quantile_preds, rtol=0, atol=0)
        torch.testing.assert_close(a.quantile_preds, self.call(model).quantile_preds, rtol=0, atol=0)
        self.assertNotEqual(a.loss.item(), b.loss.item())

    def test_only_fusion_updates_and_valid_text_changes_prediction(self):
        model = self.model().train()
        frozen = {n: p.detach().clone() for n, p in model.backbone.named_parameters()}
        opt = torch.optim.AdamW(model.fusion.parameters(), lr=.01)
        for _ in range(4):
            opt.zero_grad()
            result = self.call(model, future_target=self.y)
            self.assertTrue(torch.isfinite(result.loss))
            result.loss.backward()
            opt.step()
        for name, p in model.backbone.named_parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, frozen[name]))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.fusion.parameters()))
        a = self.call(model).quantile_preds
        changed = self.text.clone()
        changed[1] = torch.randn_like(changed[1])
        b = model(context=self.x, group_ids=self.groups, num_output_patches=2,
                  text_embeddings=changed, text_mask=self.mask).quantile_preds
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
        self.assertFalse(torch.allclose(a[1], b[1]))

    def test_masked_padding_and_no_text_restore_native_even_after_updates(self):
        model = self.model()
        with torch.no_grad():
            model.fusion.output.weight.normal_(std=.1)
        changed = self.text.clone()
        changed[~self.mask] = float('nan')
        a = self.call(model).quantile_preds
        b = model(context=self.x, group_ids=self.groups, num_output_patches=2,
                  text_embeddings=changed, text_mask=self.mask).quantile_preds
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        empty = torch.zeros_like(self.mask)
        a = model(context=self.x, group_ids=self.groups, num_output_patches=2,
                  text_embeddings=changed, text_mask=empty).quantile_preds
        b = model.backbone(context=self.x, group_ids=self.groups, num_output_patches=2).quantile_preds
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(a, model(context=self.x, group_ids=self.groups,
                                   num_output_patches=2).quantile_preds, rtol=0, atol=0)

    def test_invalid_visible_text_is_rejected_and_checkpoint_roundtrips(self):
        model = self.model()
        with self.assertRaises(ValueError):
            model(context=self.x, group_ids=self.groups, text_embeddings=self.text[:1], text_mask=self.mask[:1])
        bad = self.text.clone()
        bad[0, 0, 0] = float('nan')
        with self.assertRaises(ValueError):
            model(context=self.x, text_embeddings=bad, text_mask=self.mask)
        with torch.no_grad():
            model.fusion.output.weight.normal_(std=.1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'adapter.pt'
            model.save_adapter(path)
            restored = Chronos2PatchTextFusion.load_adapter(backbone(), path)
            torch.testing.assert_close(self.call(restored).quantile_preds,
                                       self.call(model).quantile_preds, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
