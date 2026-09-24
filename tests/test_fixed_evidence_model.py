"""Full fixed-evidence forward path against the real native Chronos-2 head."""
from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from tests.test_fixed_evidence_cache import model as numeric_model,multivariate_fixture
from timeline_v2.fixed_evidence.data import build_evidence
from timeline_v2.fixed_evidence.cache import encode_numeric,native_cache
from timeline_v2.fixed_evidence.readout import ordered_quantiles

ROOT=Path(__file__).resolve().parents[1]


class FullModelTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'timeline_v2/fixed_evidence/model.py').exists(),'full model implementation missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.model')
        torch.set_num_threads(2)

    def fixture(self,root,arm='FULL'):
        bundle=multivariate_fixture(root);e=build_evidence(bundle,['a:1','b:1']);base=numeric_model()
        cache=encode_numeric(base,e)
        m=self.p.FixedEvidenceForecaster(base,dict(arm=arm,text_dim=4,width=8,heads=2,u_dim=4))
        return e,base,cache,m

    def test_zero_initialized_full_and_all_registered_fusion_arms_match_shared_base(self):
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,_=self.fixture(Path(d))
            native=base.predict_from_cache(native_cache(cache)).quantile_preds.reshape(2,2,3,48)[...,[0,8,40]]
            expected=ordered_quantiles(native,(.1,.5,.9))
            for arm in ('FULL','ORDINARY_ESM','TIME_ESM','NO_A','NO_B','NO_C','SHARED_BASE'):
                with self.subTest(arm=arm):
                    m=self.p.FixedEvidenceForecaster(base,dict(arm=arm,text_dim=4,width=8,heads=2,u_dim=4))
                    out=m(e,cache)
                    torch.testing.assert_close(out.quantiles,expected,rtol=0,atol=0)
                    self.assertEqual(out.quantiles.shape,(2,2,3,3))
                    self.assertEqual(out.record_ids,e.record_ids)

    def test_complete_path_has_first_step_output_gradient_then_query_key_value_gradients(self):
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,m=self.fixture(Path(d));m.train()
            saved={n:p.detach().clone() for n,p in m.backbone.named_parameters()}
            optimizer=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.01)
            for step in range(3):
                optimizer.zero_grad();out=m(e,cache)
                loss=(out.median-98).square().mean()+.01*out.quantiles.square().mean()
                loss.backward()
                if step==0:self.assertGreater(m.fusion.output.weight.grad.abs().sum().item(),0)
                optimizer.step()
            for layer in (m.fusion.query,m.fusion.key,m.fusion.value):
                self.assertIsNotNone(layer.weight.grad)
                self.assertGreater(layer.weight.grad.abs().sum().item(),0)
            for name,p in m.backbone.named_parameters():
                self.assertFalse(p.requires_grad);self.assertIsNone(p.grad)
                torch.testing.assert_close(p,saved[name],rtol=0,atol=0)
            self.assertFalse(m.backbone.training)

    def test_drop_all_new_restores_shared_base_even_after_adapter_changes(self):
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,m=self.fixture(Path(d))
            with torch.no_grad():m.fusion.output.weight.normal_(std=.1);m.readout.interval.projection.bias.fill_(1.)
            dropped=m(e,cache,drop_views=('E','S','M'),disable_interval=True)
            reference=self.p.FixedEvidenceForecaster(base,dict(arm='SHARED_BASE',text_dim=4,width=8,heads=2,u_dim=4))(e,cache)
            torch.testing.assert_close(dropped.quantiles,reference.quantiles,rtol=0,atol=0)
            self.assertEqual(dropped.diagnostics['active_new_sources'],0)

    def test_dropping_only_raw_text_keeps_score_and_memory_sources(self):
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,m=self.fixture(Path(d))
            with torch.no_grad():m.fusion.output.weight.normal_(std=.3)
            out=m(e,cache,drop_views=('E',))
            self.assertFalse(out.diagnostics['source_mask'][...,0].any())
            self.assertTrue(out.diagnostics['source_mask'][...,1:].any())
            self.assertGreater(out.diagnostics['delta_hidden_max'],0)
            self.assertTrue(out.advice_mask.any())

    def test_same_fixed_postprocess_once_per_arm_and_no_target_argument(self):
        class Post:
            identity={'operation':'add','offset':3}
            def __init__(self):self.calls=0
            def __call__(self,q,*,context=None):self.calls+=1;return q+3
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,_=self.fixture(Path(d));post=Post()
            for arm in ('FULL','ORDINARY_ESM','SHARED_BASE'):
                m=self.p.FixedEvidenceForecaster(base,dict(arm=arm,text_dim=4,width=8,heads=2,u_dim=4),fixed_postprocess=post)
                m(e,cache)
            self.assertEqual(post.calls,3)
            with self.assertRaises(TypeError):m(e,cache,future_target=torch.zeros(2,2,3))

    def test_adapter_roundtrip_requires_same_upstream_identity_and_separates_parameter_groups(self):
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,m=self.fixture(Path(d));path=Path(d)/'adapter.pt'
            with torch.no_grad():m.fusion.output.weight.normal_(std=.05)
            expected=m(e,cache).quantiles.detach();m.save_adapter(path)
            other=numeric_model();restored=self.p.FixedEvidenceForecaster.load_adapter(other,path)
            torch.testing.assert_close(restored(e,cache).quantiles,expected,rtol=0,atol=0)
            report=m.parameter_report()
            for group in ('base','inputs','A','B','C','F','U'):self.assertIn(group,report)
            self.assertEqual(report['base']['trainable'],0)
            self.assertEqual(sum(report[k]['trainable'] for k in ('base','inputs','A','B','C','F','U')),
                             sum(p.numel() for p in m.parameters() if p.requires_grad))
            other.fixed_evidence_identity['model_revision']='wrong'
            with self.assertRaisesRegex(ValueError,'identity|revision'):self.p.FixedEvidenceForecaster.load_adapter(other,path)

    def test_wrong_numeric_cache_or_changed_frozen_backbone_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,m=self.fixture(Path(d));changed=e.context.clone();changed[0,0,0]+=1
            with self.assertRaisesRegex(ValueError,'cache|identity'):m(replace(e,context=changed),cache)
            with torch.no_grad():next(m.backbone.parameters()).add_(.1)
            with self.assertRaisesRegex(ValueError,'frozen|cache|identity'):m(e,cache)

    def test_point_to_patch_reduction_uses_only_valid_points_and_keeps_final_short_patch(self):
        point=torch.tensor([[[[1.],[3.],[5.],[7.],[9.]]]])
        mask=torch.tensor([[[True,True,False,True,True]]])
        result=self.p.points_to_patches(point,mask,patch_size=2,num_patches=3)
        torch.testing.assert_close(result,torch.tensor([[[[2.],[7.],[9.]]]]))

    def test_masked_horizon_padding_does_not_add_phantom_memory_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,m=self.fixture(Path(d))
            with torch.no_grad():m.fusion.output.weight.normal_(std=1.)
            padded=replace(e,target_times=F.pad(e.target_times,(0,2)),target_mask=F.pad(e.target_mask,(0,2)),
                lead_hours=F.pad(e.lead_hours,(0,2)),score_values=F.pad(e.score_values,(0,0,0,2)),
                score_status=F.pad(e.score_status,(0,2)),score_reference=F.pad(e.score_reference,(0,2)),
                reference_mask=F.pad(e.reference_mask,(0,2)))
            longer_cache=encode_numeric(base,padded)
            updates=[]
            hook=m.fusion.register_forward_hook(lambda module,args,out:updates.append(out.detach().clone()))
            a=m(e,cache);b=m(padded,longer_cache);hook.remove()
            torch.testing.assert_close(updates[0],updates[1][:,:,:3],rtol=1e-6,atol=1e-6)
            torch.testing.assert_close(a.quantiles,b.quantiles[...,:3],rtol=1e-6,atol=1e-6)
            self.assertEqual(b.quantiles[...,3:].abs().sum().item(),0)

    def test_saved_adapter_cannot_silently_change_fixed_postprocess(self):
        class TimesTwo(torch.nn.Module):
            def __init__(self):super().__init__();self.register_buffer('factor',torch.tensor(2.))
            def forward(self,q,*,context=None):return q*self.factor
        with tempfile.TemporaryDirectory() as d:
            e,base,cache,_=self.fixture(Path(d));post=TimesTwo()
            m=self.p.FixedEvidenceForecaster(base,dict(arm='FULL',text_dim=4,width=8,heads=2,u_dim=4),fixed_postprocess=post)
            path=Path(d)/'adapter.pt';m.save_adapter(path)
            with self.assertRaisesRegex(ValueError,'postprocess'):self.p.FixedEvidenceForecaster.load_adapter(numeric_model(),path)
            restored=self.p.FixedEvidenceForecaster.load_adapter(numeric_model(),path,fixed_postprocess=TimesTwo())
            torch.testing.assert_close(restored(e,cache).quantiles,m(e,cache).quantiles,rtol=0,atol=0)
            with torch.no_grad():post.factor.add_(1)
            with self.assertRaisesRegex(ValueError,'postprocess'):m(e,cache)


if __name__=='__main__':unittest.main()
