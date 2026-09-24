"""C/U semantics and numerical contracts; all inputs/outcomes are synthetic."""
from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
import unittest

import torch

from tests.test_fixed_evidence_relations import evidence
from timeline_v2.fixed_evidence.relations import SourceRelations
from timeline_v2.fixed_evidence.response import ResponseTransfer

ROOT=Path(__file__).resolve().parents[1]
LEVELS=(.1,.25,.5,.75,.9)


def crossed_quantiles():
    return torch.tensor([[[[8.,2.],[3.,-1.],[5.,0.],[4.,-2.],[9.,1.]]]])


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'timeline_v2/fixed_evidence/readout.py').exists(),'shared/interval readout missing')
        self.assertTrue((ROOT/'timeline_v2/fixed_evidence/reliability.py').exists(),'reliability implementation missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.readout')
        self.c=importlib.import_module('timeline_v2.fixed_evidence.reliability')
        torch.set_num_threads(2);torch.manual_seed(61)

    def fixture(self,root,*,empty=False):
        e=evidence(root)
        if empty:e=replace(e,text_mask=torch.zeros_like(e.text_mask),score_status=torch.ones_like(e.score_status),memory_mask=torch.zeros_like(e.memory_mask))
        canonical=SourceRelations(text_dim=4,width=8,heads=2)(e)
        hidden=torch.randn(1,1,3,4)
        response=ResponseTransfer(hidden_dim=4,evidence_dim=8,width=8)(hidden,canonical,e,e.lead_hours)
        reference=torch.zeros(1,1,3,2);reference_mask=torch.zeros_like(reference,dtype=torch.bool)
        model=self.c.EvidenceReliability(hidden_dim=4,evidence_dim=8,width=8,u_dim=4)
        kwargs=dict(baseline=torch.full((1,1,3),100.),scale=torch.full((1,1,1),10.))
        return e,canonical,response,hidden,reference,reference_mask,model,kwargs

    def test_ordering_preserves_median_and_has_hand_checked_sorted_tails(self):
        q=crossed_quantiles();ordered=self.p.ordered_quantiles(q,LEVELS)
        expected=torch.tensor([[[[3.,-1.],[5.,0.],[5.,0.],[5.,0.],[9.,1.]]]])
        torch.testing.assert_close(ordered,expected,rtol=0,atol=0)
        self.assertTrue(torch.equal(ordered[:,:,2],q[:,:,2]))
        torch.testing.assert_close(q,crossed_quantiles(),rtol=0,atol=0)
        for levels in ((.1,.9),(.5,.1,.9),(.1,.5,.5),(.1,float('nan'),.5)):
            with self.assertRaises(ValueError):self.p.ordered_quantiles(torch.zeros(1,1,len(levels),2),levels)

    def test_interval_identity_asymmetric_bounds_order_and_finite_gradients(self):
        q=self.p.ordered_quantiles(crossed_quantiles(),LEVELS).requires_grad_()
        layer=self.p.IntervalReadout(LEVELS,u_dim=4);u=torch.randn(1,1,2,4)
        out=layer(q,u)
        torch.testing.assert_close(out,q,rtol=0,atol=0)
        torch.testing.assert_close(layer.scales(u),torch.ones(1,1,2,2),rtol=0,atol=0)
        out.sum().backward();self.assertTrue(torch.isfinite(q.grad).all())
        self.assertGreater(layer.projection.weight.grad.abs().sum().item(),0)
        with torch.no_grad():layer.projection.bias.copy_(torch.tensor([100.,-100.]))
        changed=layer(q,u)
        torch.testing.assert_close(changed[:,:,2],q[:,:,2],rtol=0,atol=0)
        self.assertTrue((changed.diff(dim=-2)>=0).all())
        torch.testing.assert_close(layer.scales(u),torch.tensor([2.,.5]).expand(1,1,2,2))

    def test_fixed_postprocess_is_shared_and_applied_exactly_once(self):
        class AddTwo:
            def __init__(self):self.calls=0
            def __call__(self,q,*,context=None):self.calls+=1;return q+2
        post=AddTwo();layer=self.p.SharedReadout(LEVELS,u_dim=4,fixed_postprocess=post)
        q=crossed_quantiles();out=layer(q,torch.randn(1,1,2,4),use_interval=True)
        self.assertEqual(post.calls,1)
        torch.testing.assert_close(out.quantiles,self.p.ordered_quantiles(q+2,LEVELS),rtol=0,atol=0)
        self.assertGreater(out.correction_count,0);self.assertGreater(out.correction_max,0)

    def test_missing_quantiles_are_cleaned_but_visible_nan_is_rejected(self):
        q=crossed_quantiles();q[:,:,:,-1]=float('nan');valid=torch.tensor([[[True,False]]])
        ordered=self.p.ordered_quantiles(q,LEVELS,mask=valid)
        self.assertTrue(torch.isfinite(ordered).all());self.assertEqual(ordered[:,:,:,-1].abs().sum().item(),0)
        layer=self.p.IntervalReadout(LEVELS,u_dim=4)
        u=torch.zeros(1,1,2,4);u[:,:,-1]=float('nan')
        self.assertTrue(torch.isfinite(layer(ordered,u,mask=valid)).all())
        q[0,0,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):self.p.ordered_quantiles(q,LEVELS,mask=valid)

    def test_all_missing_sources_have_zero_weights_advice_and_interval_condition(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,r,h,ref,rm,m,kw=self.fixture(Path(d),empty=True)
            out=m(h,c,r,e.lead_hours,ref,rm,**kw)
            for value in (out.r,out.advice,out.u):self.assertEqual(value.abs().sum().item(),0)
            self.assertFalse(out.advice_mask.any());self.assertFalse(out.source_mask.any())

    def test_neutral_is_supported_unknown_is_not_and_weights_only_use_supported_sources(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,r,h,ref,rm,m,kw=self.fixture(Path(d))
            out=m(h,c,r,e.lead_hours,ref,rm,**kw)
            self.assertEqual(out.advice_mask[0,0,:,0].tolist(),[False,True,True])
            self.assertEqual(out.advice_mask[0,0,:,1].tolist(),[True,False,True])
            self.assertEqual(out.r[~out.source_mask].abs().sum().item(),0)
            torch.testing.assert_close(out.r.sum(-1),torch.ones(1,1,3))
            self.assertEqual(out.disagreement_mask[0,0].tolist(),[False,False,True])
            self.assertAlmostEqual(out.disagreement[0,0,2].item(),
                (out.advice[0,0,2,0]-out.advice[0,0,2,1]).abs().item(),places=5)

    def test_missing_reference_is_not_observed_zero_or_nan(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,r,h,ref,rm,m,kw=self.fixture(Path(d))
            missing=m(h,c,r,e.lead_hours,ref,rm,**kw)
            observed=m(h,c,r,e.lead_hours,ref,torch.ones_like(rm),**kw)
            self.assertFalse(torch.allclose(missing.advice,observed.advice))
            nanref=ref.clone();nanref[:]=float('nan')
            clean=m(h,c,r,e.lead_hours,nanref,rm,**kw)
            torch.testing.assert_close(missing.advice,clean.advice,rtol=0,atol=0)
            with self.assertRaisesRegex(ValueError,'nonfinite'):m(h,c,r,e.lead_hours,nanref,torch.ones_like(rm),**kw)

    def test_advice_is_in_same_target_units_and_auxiliary_gradients_reach_both_readouts(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,r,h,ref,rm,m,kw=self.fixture(Path(d))
            for head in (m.score_advice,m.memory_advice):
                with torch.no_grad():head[-1].weight.zero_();head[-1].bias.fill_(2.)
            out=m(h,c,r,e.lead_hours,ref,rm,**kw)
            torch.testing.assert_close(out.advice[out.advice_mask],torch.full_like(out.advice[out.advice_mask],120.))
            self.assertEqual(out.disagreement[0,0,2].item(),0)
            ((out.advice-110).square()*out.advice_mask).sum().backward()
            self.assertGreater(m.score_advice[-1].weight.grad.abs().sum().item(),0)
            self.assertGreater(m.memory_advice[-1].weight.grad.abs().sum().item(),0)

    def test_absent_evidence_cannot_change_intervals_via_a_trained_bias(self):
        q=self.p.ordered_quantiles(crossed_quantiles(),LEVELS)
        layer=self.p.IntervalReadout(LEVELS,u_dim=4)
        with torch.no_grad():layer.projection.bias.fill_(1.)
        out=layer(q,torch.zeros(1,1,2,4),support=torch.zeros(1,1,2,dtype=torch.bool))
        torch.testing.assert_close(out,q,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
