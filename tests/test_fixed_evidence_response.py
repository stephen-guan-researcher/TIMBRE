"""Bounded downstream response transfer never extrapolates missing evidence."""
from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
import unittest

import torch

from tests.test_fixed_evidence_relations import evidence

ROOT=Path(__file__).resolve().parents[1]


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'timeline_v2/fixed_evidence/response.py').exists(),'response transfer implementation missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.response')
        self.a=importlib.import_module('timeline_v2.fixed_evidence.relations')
        torch.set_num_threads(2);torch.manual_seed(6)

    def call(self,root,*,mask=None):
        e=evidence(root)
        if mask is not None:e=replace(e,memory_mask=torch.tensor([mask]),memory=torch.tensor([[1.,2.,4.]]),
            dispersion=torch.tensor([[.1,.2,.4]]),effective_count=torch.ones(1,3),memory_times=torch.tensor([[0.,24.,120.]]))
        c=self.a.SourceRelations(text_dim=4,width=8,heads=2)(e)
        m=self.p.ResponseTransfer(hidden_dim=4,evidence_dim=8,width=8)
        return e,c,m,torch.arange(8,dtype=torch.float32).reshape(1,1,2,4)

    def test_zero_initialization_preserves_original_curve_and_weights(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,m,h=self.call(Path(d));original=e.memory.clone();weights=e.memory_receipts[0]['weights']
            out=m(h,c,e,e.memory_times)
            torch.testing.assert_close(out.curve,e.memory,rtol=0,atol=0)
            self.assertEqual(out.mask.tolist(),e.memory_mask.tolist())
            torch.testing.assert_close(out.amplitude,torch.ones_like(out.amplitude),rtol=0,atol=0)
            torch.testing.assert_close(out.warp,e.memory_times.float(),rtol=0,atol=0)
            torch.testing.assert_close(e.memory,original,rtol=0,atol=0)
            self.assertEqual(weights,e.memory_receipts[0]['weights'])

    def test_internal_gap_and_outside_support_are_invalid_not_clamped_zero(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,m,h=self.call(Path(d))
            out=m(h,c,e,torch.tensor([[-1.,0.,12.,24.,72.,120.,121.]]))
            self.assertEqual(out.mask.tolist(),[[False,True,False,False,False,True,False]])
            self.assertEqual(out.curve[~out.mask].abs().sum().item(),0)

    def test_interpolation_transfers_statistics_and_has_finite_parameter_gradients(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,m,h=self.call(Path(d),mask=[True,True,True])
            out=m(h,c,e,torch.tensor([[12.,72.]]))
            torch.testing.assert_close(out.curve,torch.tensor([[1.5,3.]]))
            torch.testing.assert_close(out.dispersion,torch.tensor([[.15,.3]]))
            out.curve.sum().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
            self.assertGreater(m.clock.weight.grad.abs().sum().item(),0)
            self.assertGreater(m.amplitude_head[-1].weight.grad.abs().sum().item(),0)

    def test_extreme_parameters_still_have_monotone_bounded_time_and_amplitude(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,m,h=self.call(Path(d),mask=[True,True,True]);leads=torch.tensor([[0.,10.,30.,100.]])
            with torch.no_grad():m.clock.bias.copy_(torch.tensor([50.,-50.]));m.amplitude_head[-1].bias.fill_(50.)
            out=m(h,c,e,leads)
            self.assertTrue((out.warp.diff()>0).all())
            self.assertTrue(((out.alpha>=.5)&(out.alpha<=2)).all())
            self.assertTrue((out.beta.abs()<=30).all())
            self.assertTrue(((out.amplitude>=0)&(out.amplitude<=2)).all())

    def test_duplicate_clock_points_must_agree_and_unknown_curve_stays_missing(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,m,h=self.call(Path(d),mask=[True,True,True])
            duplicate=replace(e,memory_times=torch.tensor([[0.,0.,120.]]),memory=torch.tensor([[1.,1.,4.]]),dispersion=torch.tensor([[.1,.1,.4]]))
            out=m(h,c,duplicate,torch.tensor([[0.,60.,120.]]))
            torch.testing.assert_close(out.curve,torch.tensor([[1.,2.5,4.]]))
            bad=replace(duplicate,memory=torch.tensor([[1.,2.,4.]]))
            with self.assertRaisesRegex(ValueError,'duplicate'):m(h,c,bad,torch.tensor([[0.]]))
            absent=replace(e,memory_mask=torch.zeros_like(e.memory_mask))
            empty=m(h,c,absent,torch.tensor([[0.,60.]]));self.assertFalse(empty.mask.any())
            self.assertTrue(torch.isfinite(empty.curve).all())

    def test_reference_follows_same_clock_but_keeps_independent_mask(self):
        with tempfile.TemporaryDirectory() as d:
            e,c,m,h=self.call(Path(d),mask=[True,True,True])
            self.assertTrue(hasattr(e,'memory_reference'),'memory reference must not be silently replaced with zero')
            e=replace(e,memory_reference=torch.tensor([[100.,110.,130.]]),memory_reference_mask=torch.tensor([[True,False,True]]))
            out=m(h,c,e,torch.tensor([[0.,12.,72.,120.]]))
            self.assertEqual(out.reference_mask.tolist(),[[True,False,False,True]])
            self.assertEqual(out.reference.tolist(),[[100.,0.,0.,130.]])


if __name__=='__main__':unittest.main()
