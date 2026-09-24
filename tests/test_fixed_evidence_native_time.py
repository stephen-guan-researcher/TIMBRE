"""Forecast positions must follow native history clocks, never the label count."""
from dataclasses import replace
from datetime import datetime
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from tests.test_fixed_evidence_cache import model, multivariate_fixture
from timeline_v2.fixed_evidence.cache import encode_numeric, native_cache
from timeline_v2.fixed_evidence.data import build_evidence
from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster, points_to_patches
from timeline_v2.fixed_evidence.readout import ordered_quantiles


def clocks(history, targets):
    def stamps(values):
        return torch.tensor([[datetime.fromisoformat(x+'T00:00:00+00:00').timestamp() for x in values]], dtype=torch.float64)
    return SimpleNamespace(history_times=stamps(history), history_mask=torch.ones(1,len(history),dtype=torch.bool),
        target_times=stamps(targets), target_mask=torch.ones(1,len(targets),dtype=torch.bool))


class NativeClockTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_evidence.native_time'),
                             'native clock-to-output mapping missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.native_time')

    def test_real_daily_gap_and_sparse_horizons_use_history_end_not_origin(self):
        e=clocks(['2011-06-21','2011-06-22','2011-06-23'], ['2011-06-25','2011-06-26','2011-06-30'])
        self.assertEqual(self.p.native_target_positions(e).tolist(), [[1,2,6]])

    def test_calendar_month_start_gap_and_leap_month_end_are_not_fixed_days(self):
        e=clocks(['2019-11-01','2019-12-01','2020-01-01'], ['2020-03-01','2020-04-01','2020-05-01'])
        self.assertEqual(self.p.native_target_positions(e).tolist(), [[1,2,3]])
        e=clocks(['2019-12-31','2020-01-31','2020-02-29'], ['2020-03-31','2020-04-30','2020-05-31'])
        self.assertEqual(self.p.native_target_positions(e).tolist(), [[0,1,2]])

    def test_off_grid_past_targets_ambiguous_history_and_broken_masks_refused(self):
        examples=[clocks(['2020-01-01','2020-01-03','2020-01-05'], ['2020-01-06']),
                  clocks(['2020-01-01','2020-01-02','2020-01-03'], ['2020-01-03']),
                  clocks(['2020-01-01','2020-02-01'], ['2020-03-01'])]
        for e in examples:
            with self.assertRaises(ValueError): self.p.native_target_positions(e)
        e=clocks(['2020-01-01','2020-01-02','2020-01-03'], ['2020-01-04','2020-01-05'])
        e.history_mask[0,1]=False
        with self.assertRaisesRegex(ValueError,'history|grid'): self.p.native_target_positions(e)

    def test_left_padded_history_and_right_padded_targets_do_not_change_positions(self):
        e=clocks(['2020-01-01','2020-01-02','2020-01-03'], ['2020-01-05','2020-01-07'])
        e.history_times=F.pad(e.history_times,(2,0));e.history_mask=F.pad(e.history_mask,(2,0))
        e.target_times=F.pad(e.target_times,(0,2));e.target_mask=F.pad(e.target_mask,(0,2))
        self.assertEqual(self.p.native_target_positions(e).tolist(), [[1,3,0,0]])


class NativeAlignmentRegressions(unittest.TestCase):
    def setUp(self): torch.set_num_threads(2)

    def test_cache_covers_forty_first_native_step_not_just_three_target_labels(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);base=model()
            cache=encode_numeric(base,e)
            # The existing fixture has a 3-hour history grid and leads 0,24,120.
            self.assertEqual(cache.hidden.shape[2],3)
            with self.assertRaisesRegex(ValueError,'patch'): encode_numeric(base,e,num_output_patches=2)

    def test_all_arms_read_sparse_native_positions_not_first_three_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1','b:1']);base=model()
            cache=encode_numeric(base,e,num_output_patches=3)
            raw=base.predict_from_cache(native_cache(cache)).quantile_preds.reshape(2,2,3,48)
            expected=ordered_quantiles(raw[...,[0,8,40]],(.1,.5,.9))
            for arm in ('FULL','ORDINARY_ESM','TIME_ESM','NO_A','NO_B','NO_C','SHARED_BASE'):
                m=FixedEvidenceForecaster(base,dict(arm=arm,text_dim=4,width=8,heads=2,u_dim=4))
                torch.testing.assert_close(m(e,cache).quantiles,expected,rtol=0,atol=0)

    def test_fusion_queries_use_the_corresponding_future_patch_across_a_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);base=model()
            leads=torch.tensor([[45.,48.,51.]],dtype=torch.float64)
            e=replace(e,lead_hours=leads,target_times=e.origins[:,None]+leads*3600)
            cache=encode_numeric(base,e,num_output_patches=2)
            m=FixedEvidenceForecaster(base,dict(arm='FULL',text_dim=4,width=8,heads=2,u_dim=4))
            seen=[];hook=m.fusion.register_forward_pre_hook(lambda module,args:seen.append(args[0].detach().clone()))
            m(e,cache);hook.remove()
            torch.testing.assert_close(seen[0],cache.hidden[:,:,[0,1,1]],rtol=0,atol=0)

    def test_point_updates_reduce_by_actual_native_patch_and_keep_gradients(self):
        self.assertIn('point_indices',inspect.signature(points_to_patches).parameters)
        points=torch.tensor([[[[2.],[4.],[6.]]]],requires_grad=True)
        mask=torch.ones(1,1,3,dtype=torch.bool)
        result=points_to_patches(points,mask,patch_size=16,num_patches=2,
                                point_indices=torch.tensor([[15,16,17]]))
        torch.testing.assert_close(result,torch.tensor([[[[2.],[5.]]]]))
        result.sum().backward()
        torch.testing.assert_close(points.grad,torch.tensor([[[[1.],[.5],[.5]]]]))

    def test_runner_native_reference_uses_same_actual_target_clock(self):
        from chronos.chronos2.model import Chronos2Model
        from tests.test_fixed_evidence_training import run_fixture
        from timeline_v2.fixed_evidence.data import load_bundle
        from timeline_v2.fixed_evidence.runner import train_run
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,mc,config=run_fixture(root);config['max_updates']=1
            result=train_run(data,mc,config,root/'run')
            saved=[json.loads(line) for line in Path(result['native']['predictions']['path']).read_text().splitlines()]
            bundle=load_bundle(data)
            base=Chronos2Model.from_pretrained(config['numeric_snapshot']['path'],local_files_only=True).eval().requires_grad_(False)
            for row in saved:
                e=build_evidence(bundle,[row['record_id']])
                context=F.pad(e.context.masked_fill(~e.context_mask,float('nan')).flatten(0,1),(12,0),value=float('nan'))
                mask=F.pad(e.context_mask.flatten(0,1),(12,0))
                with torch.no_grad():
                    direct=base(context=context,context_mask=mask,group_ids=e.group_ids.flatten(),num_output_patches=3).quantile_preds
                want=ordered_quantiles(direct[None,..., [0,8,40]],(.1,.5,.9))[0]
                torch.testing.assert_close(torch.tensor(row['quantiles']),want,rtol=1e-6,atol=1e-5)


if __name__=='__main__': unittest.main()
