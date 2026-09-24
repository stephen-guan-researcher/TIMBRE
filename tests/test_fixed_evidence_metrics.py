"""Hand-calculated objectives, complete-group weighting and target isolation."""
from dataclasses import replace
from datetime import datetime,timedelta,timezone
import copy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch
import numpy as np

from timeline_v2.fixed_evidence.types import ForecastOutput,TrainTargets


def output(q,*,advice=None,advice_mask=None,enabled=True):
    b,v,_,t=q.shape
    if advice is None:advice=q.new_zeros(b,v,t,2)
    if advice_mask is None:advice_mask=torch.zeros_like(advice,dtype=torch.bool)
    return ForecastOutput(q,q[:,:,1],advice,advice_mask,{'advice_loss_enabled':enabled},
                          tuple('r'+str(i) for i in range(b)))


class ForecastLossTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_evidence.losses'),
                             'the training objective must be implemented separately from inference')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.losses')
        self.config={'levels':(.1,.5,.9)}

    def test_hand_calculated_median_pinball_and_same_target_advice(self):
        q=torch.tensor([[[[1.],[5.],[9.]]]],requires_grad=True)
        advice=torch.tensor([[[[2.,6.]]]],requires_grad=True)
        out=output(q,advice=advice,advice_mask=torch.ones_like(advice,dtype=torch.bool))
        y=TrainTargets(torch.zeros(1,1,1),torch.ones(1,1,1,dtype=torch.bool),out.record_ids)
        terms=self.p.loss_components(out,y,torch.ones(1,1,1),self.config)
        self.assertAlmostEqual(float(terms['median'].detach()),5.)
        self.assertAlmostEqual(float(terms['pinball'].detach()),4.3/3,places=6)
        self.assertAlmostEqual(float(terms['advice'].detach()),4.)
        self.assertAlmostEqual(float(terms['loss'].detach()),5.+4.3/3+.4,places=6)
        terms['loss'].backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        torch.testing.assert_close(advice.grad,torch.full_like(advice,.05))

    def test_long_and_short_horizons_have_equal_group_weight_and_empty_group_is_skipped(self):
        q=torch.zeros(3,1,3,4,requires_grad=True);out=output(q)
        values=torch.tensor([[[1.,float('nan'),float('nan'),float('nan')]],
                             [[3.,3.,3.,3.]],[[float('nan')]*4]])
        mask=torch.tensor([[[1,0,0,0]],[[1,1,1,1]],[[0,0,0,0]]],dtype=torch.bool)
        y=TrainTargets(values,mask,out.record_ids)
        terms=self.p.loss_components(out,y,torch.ones(3,1,1),self.config)
        self.assertEqual((terms['valid_groups'],terms['skipped_groups']),(2,1))
        self.assertAlmostEqual(float(terms['median'].detach()),2.)
        self.assertAlmostEqual(float(terms['pinball'].detach()),1.)
        self.assertAlmostEqual(float(terms['loss'].detach()),3.)
        terms['loss'].backward();self.assertTrue(torch.isfinite(q.grad).all())
        self.assertEqual(float(q.grad[2].abs().sum()),0.)

    def test_fixed_history_scale_normalizes_all_three_terms_and_never_receives_gradients(self):
        q=torch.tensor([[[[1.],[5.],[9.]]]],requires_grad=True)
        advice=torch.tensor([[[[2.,6.]]]],requires_grad=True)
        out=output(q,advice=advice,advice_mask=torch.ones_like(advice,dtype=torch.bool))
        labels=torch.zeros(1,1,1,requires_grad=True)
        y=TrainTargets(labels,torch.ones_like(labels,dtype=torch.bool),out.record_ids)
        loss=self.p.forecast_loss(out,y,torch.full((1,1,1),2.),self.config)
        self.assertAlmostEqual(float(loss.detach()),(5.+4.3/3+.4)/2,places=6)
        loss.backward();self.assertIsNone(labels.grad)

    def test_disabled_advice_supervision_is_really_absent(self):
        q=torch.tensor([[[[1.],[5.],[9.]]]],requires_grad=True)
        advice=torch.full((1,1,1,2),999.,requires_grad=True)
        out=output(q,advice=advice,advice_mask=torch.ones_like(advice,dtype=torch.bool),enabled=False)
        y=TrainTargets(torch.zeros(1,1,1),torch.ones(1,1,1,dtype=torch.bool),out.record_ids)
        terms=self.p.loss_components(out,y,torch.ones(1,1,1),self.config)
        self.assertEqual(float(terms['advice'].detach()),0.)
        self.assertEqual(terms['advice_groups'],0)
        terms['loss'].backward();self.assertIsNone(advice.grad)

    def test_invalid_targets_identity_scales_and_visible_predictions_fail_closed(self):
        q=torch.tensor([[[[1.],[5.],[9.]]]])
        out=output(q);y=TrainTargets(torch.zeros(1,1,1),torch.ones(1,1,1,dtype=torch.bool),out.record_ids)
        for scale in [torch.zeros(1,1,1),torch.full((1,1,1),float('nan')),torch.ones(1,1,2),
                      torch.ones(1,1,1,requires_grad=True)]:
            with self.subTest(scale=scale),self.assertRaises(ValueError):
                self.p.forecast_loss(out,y,scale,self.config)
        with self.assertRaisesRegex(ValueError,'record'):
            self.p.forecast_loss(out,replace(y,record_ids=('other',)),torch.ones(1,1,1),self.config)
        invalid=q.clone();invalid[0,0,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):
            self.p.forecast_loss(output(invalid),y,torch.ones(1,1,1),self.config)
        with self.assertRaisesRegex(ValueError,'median'):
            self.p.forecast_loss(replace(out,median=out.median+1),y,torch.ones(1,1,1),self.config)

    def test_wholly_unlabelled_minibatch_signals_skip_instead_of_zero_loss_or_nan(self):
        out=output(torch.zeros(2,1,3,1,requires_grad=True))
        y=TrainTargets(torch.full((2,1,1),float('nan')),torch.zeros(2,1,1,dtype=torch.bool),out.record_ids)
        with self.assertRaises(self.p.NoValidTargetsError) as caught:
            self.p.forecast_loss(out,y,torch.ones(2,1,1),self.config)
        self.assertEqual(caught.exception.skipped_groups,2)

    def test_changing_future_targets_changes_only_loss_not_model_forward(self):
        from tests.test_fixed_evidence_cache import model,multivariate_fixture
        from timeline_v2.fixed_evidence.cache import encode_numeric
        from timeline_v2.fixed_evidence.data import build_evidence
        from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster
        with tempfile.TemporaryDirectory() as d:
            e=build_evidence(multivariate_fixture(Path(d)),['a:1','b:1']);base=model()
            cache=encode_numeric(base,e)
            m=FixedEvidenceForecaster(base,dict(arm='FULL',text_dim=4,width=8,heads=2,u_dim=4))
            first=m(e,cache);mask=torch.ones_like(first.median,dtype=torch.bool)
            y=TrainTargets(first.median.detach().clone(),mask,e.record_ids)
            a=self.p.forecast_loss(first,y,cache.scale,self.config)
            changed=replace(y,values=y.values+100.)
            second=m(e,cache);b=self.p.forecast_loss(second,changed,cache.scale,self.config)
            torch.testing.assert_close(first.quantiles,second.quantiles,rtol=0,atol=0)
            self.assertGreater(float(b.detach()),float(a.detach()))

    def test_masked_nan_predictions_and_absent_advice_do_not_poison_gradients(self):
        q=torch.tensor([[[[1.,float('nan')],[5.,float('nan')],[9.,float('nan')]]]],requires_grad=True)
        advice=torch.full((1,1,2,2),float('nan'),requires_grad=True)
        out=output(q,advice=advice)
        y=TrainTargets(torch.tensor([[[0.,float('nan')]]]),torch.tensor([[[True,False]]]),out.record_ids)
        loss=self.p.forecast_loss(out,y,torch.ones(1,1,1),self.config)
        self.assertAlmostEqual(float(loss.detach()),5.+4.3/3,places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all());self.assertEqual(float(q.grad[...,1].abs().sum()),0.)
        self.assertTrue(torch.isfinite(advice.grad).all());self.assertEqual(float(advice.grad.abs().sum()),0.)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_fixture(root, *, split='TUNE'):
    """Three complete groups: two windows in event a, one in event b."""
    records={};predictions=[];targets=[]
    for index,(length,error,group) in enumerate([(1,1.,'event-a'),(4,3.,'event-a'),(2,9.,'event-b')]):
        rid=f'r{index}';times=[f'2020-01-{day:02d}T00:00:00Z' for day in range(2,length+2)]
        records[rid]=dict(task='synthetic-load',unit='MW',entity_id=group,group_id=group,
            origin='2020-01-01T00:00:00Z',target_times=times,variable_ids=['load'],
            input_sha256=str(index+1)*64,history_scale=[2.],mase_scale=[2.])
        predictions.append(dict(record_id=rid,input_sha256=records[rid]['input_sha256'],checkpoint_sha256='a'*64,
            target_times=times,variable_ids=['load'],quantiles=[[[0.]*length]*3]))
        targets.append(dict(record_id=rid,target_times=times,values=[[error]*length],mask=[[True]*length]))
    p=root/'predictions.jsonl';y=root/'targets.jsonl'
    p.write_text(''.join(json.dumps(row)+'\n' for row in predictions))
    y.write_text(''.join(json.dumps(row)+'\n' for row in targets))
    protocol=dict(schema='fixed-evidence-evaluation-v1',split=split,levels=[.1,.5,.9],records=records,
                  predictions_sha256=file_sha(p),targets_sha256=file_sha(y),checkpoint_sha256='a'*64)
    return p,y,protocol


class IndependentEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_evidence.evaluation'),
                             'independent saved-prediction evaluator is required')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.evaluation')

    def test_hand_calculated_numpy_mae_pinball_wis_coverage_and_scale(self):
        result=self.p.group_metrics([[[1.],[5.],[9.]]],[[0.]],[[True]],levels=[.1,.5,.9],
                                    history_scale=[2.],mase_scale=[2.])
        self.assertAlmostEqual(result['mae'],5.)
        self.assertAlmostEqual(result['pinball'],4.3/3)
        self.assertAlmostEqual(result['wis'],4.3/1.5)
        self.assertAlmostEqual(result['rmse'],5.)
        self.assertAlmostEqual(result['mase'],2.5)
        self.assertAlmostEqual(result['scaled_mae'],2.5)
        self.assertAlmostEqual(result['scaled_pinball'],4.3/6)
        self.assertEqual((result['coverage_80'],result['width_80']),(0.,8.))
        self.assertIsNone(result['coverage_90']);self.assertIsNone(result['width_90'])

    def test_numpy_and_torch_loss_agree_without_reusing_loss_implementation(self):
        from timeline_v2.fixed_evidence.losses import loss_components
        q=torch.tensor([[[[1.,2.],[5.,6.],[9.,10.]]]])
        out=output(q);y=TrainTargets(torch.tensor([[[0.,8.]]]),torch.ones(1,1,2,dtype=torch.bool),out.record_ids)
        terms=loss_components(out,y,torch.full((1,1,1),2.),{'levels':[.1,.5,.9]})
        metrics=self.p.group_metrics(q[0].numpy(),y.values[0].numpy(),y.mask[0].numpy(),
                                    levels=[.1,.5,.9],history_scale=[2.],mase_scale=[0.])
        self.assertAlmostEqual(metrics['scaled_mae'],float(terms['median']),places=6)
        self.assertAlmostEqual(metrics['scaled_pinball'],float(terms['pinball']),places=6)
        self.assertIsNone(metrics['mase'])
        self.assertEqual(metrics['mase_undefined_variables'],1)
        self.assertEqual(metrics['mae'],3.5)

    def test_saved_rows_use_equal_window_weight_then_equal_event_weight(self):
        with tempfile.TemporaryDirectory() as d:
            p,y,protocol=evaluation_fixture(Path(d))
            result=self.p.evaluate_predictions(p,y,protocol)
            task=result['by_task']['synthetic-load']
            self.assertAlmostEqual(task['record_macro']['mae'],13./3.)
            self.assertAlmostEqual(task['group_macro']['mae'],5.5)
            self.assertEqual(task['groups'],2)
            self.assertEqual(result['record_count'],3)
            self.assertNotIn('mae',result)  # No implicit cross-unit global mean.
            self.assertEqual(result['targets_sha256'],file_sha(y))

    def test_unlabelled_records_are_reported_not_zero_loss_examples(self):
        with tempfile.TemporaryDirectory() as d:
            p,y,protocol=evaluation_fixture(Path(d))
            rows=[json.loads(line) for line in y.read_text().splitlines()]
            rows[2].update(values=[[None,None]],mask=[[False,False]])
            y.write_text(''.join(json.dumps(row)+'\n' for row in rows));protocol['targets_sha256']=file_sha(y)
            result=self.p.evaluate_predictions(p,y,protocol)
            self.assertEqual(result['skipped_record_ids'],['r2'])
            self.assertEqual(result['by_task']['synthetic-load']['group_macro']['mae'],2.)
            self.assertEqual(result['by_task']['synthetic-load']['groups'],1)

    def test_masked_missing_values_are_allowed_but_visible_nan_or_crossing_is_rejected(self):
        result=self.p.group_metrics([[[1.,None],[5.,None],[9.,None]]],[[0.,None]],[[True,False]],
                                    levels=[.1,.5,.9],history_scale=[1.],mase_scale=[0.])
        self.assertEqual(result['mae'],5.)
        for q in [[[[None],[5.],[9.]]],[[[8.],[5.],[9.]]]]:
            with self.subTest(q=q),self.assertRaises(ValueError):
                self.p.group_metrics(q,[[0.]],[[True]],levels=[.1,.5,.9],history_scale=[1.],mase_scale=[1.])

    def test_missing_duplicate_wrong_clock_or_checkpoint_predictions_fail_closed(self):
        for defect in ['missing','duplicate','clock','checkpoint','variable','input','extra']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as d:
                p,y,protocol=evaluation_fixture(Path(d))
                rows=[json.loads(line) for line in p.read_text().splitlines()]
                if defect=='missing':rows.pop()
                elif defect=='duplicate':rows.append(copy.deepcopy(rows[0]))
                elif defect=='clock':rows[0]['target_times']=['2020-01-03T00:00:00Z']
                elif defect=='checkpoint':rows[0]['checkpoint_sha256']='b'*64
                elif defect=='variable':rows[0]['variable_ids']=['other']
                elif defect=='input':rows[0]['input_sha256']='f'*64
                else:rows[0]['future_values']=[1.]
                p.write_text(''.join(json.dumps(row)+'\n' for row in rows));protocol['predictions_sha256']=file_sha(p)
                with self.assertRaises(ValueError):self.p.evaluate_predictions(p,y,protocol)

    def test_final_test_is_refused_before_opening_target_file(self):
        with tempfile.TemporaryDirectory() as d:
            p,y,protocol=evaluation_fixture(Path(d),split='FINAL_TEST')
            with self.assertRaises(PermissionError):
                self.p.evaluate_predictions(p,Path(d)/'unopened-final-labels',protocol)

    def test_hash_drift_and_cross_unit_pooling_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p,y,protocol=evaluation_fixture(Path(d));p.write_text(p.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'hash'):self.p.evaluate_predictions(p,y,protocol)
            protocol['predictions_sha256']=file_sha(p);protocol['records']['r2']['unit']='USD'
            with self.assertRaisesRegex(ValueError,'unit'):self.p.evaluate_predictions(p,y,protocol)


def time_bootstrap_records():
    records={};start=datetime(2020,1,1,tzinfo=timezone.utc)
    for entity in ('a','b'):
        for i in range(8):
            origin=start+timedelta(hours=6*i)
            records[f'{entity}{i}']=dict(task='load',unit='MW',entity_id=entity,
                group_id=f'{entity}-{i//4}',origin=origin.isoformat(),
                target_times=[(origin+timedelta(hours=12)).isoformat()])
    return records


class BootstrapIndexTests(unittest.TestCase):
    def setUp(self):
        self.p=importlib.import_module('timeline_v2.fixed_evidence.evaluation')
        self.assertTrue(callable(getattr(self.p,'make_bootstrap_plan',None)),
                        'fixed dependent-sample bootstrap plan is missing')

    def test_event_resampling_keeps_complete_unequal_sized_events(self):
        with tempfile.TemporaryDirectory() as d:
            _,_,protocol=evaluation_fixture(Path(d))
            plan=self.p.make_bootstrap_plan(protocol['records'],kind='event',repetitions=20)
            samples=list(self.p.bootstrap_samples(plan))
            self.assertEqual(len(samples),20)
            for sample in samples:
                clusters=sample['events'];self.assertEqual(len(clusters),2)
                self.assertTrue(all(cluster in [[0,1],[2]] for cluster in clusters))
            # Seeded replay and input order cannot change the paired comparison.
            other=self.p.make_bootstrap_plan(dict(reversed(list(protocol['records'].items()))),
                                             kind='event',repetitions=20)
            self.assertEqual(plan,other)
            self.assertEqual(samples,list(self.p.bootstrap_samples(other)))
            self.assertGreater(len({json.dumps(s) for s in samples}),1)

    def test_time_blocks_are_contiguous_and_never_mix_series_or_individual_leads(self):
        plan=self.p.make_bootstrap_plan(time_bootstrap_records(),kind='moving_block',
            repetitions=20,block_hours=24,step_hours=6,period_hours=24)
        for sample in self.p.bootstrap_samples(plan):
            self.assertEqual(set(sample),{'a','b'})
            for entity,clusters in sample.items():
                self.assertEqual([len(c) for c in clusters],[4,4])
                for cluster in clusters:
                    self.assertEqual(cluster,list(range(cluster[0],cluster[0]+4)))
                    self.assertTrue(all(plan['record_ids'][i].startswith(entity) for i in cluster))

    def test_time_blocks_reject_short_nonperiodic_gappy_or_duplicate_origin_panels(self):
        for defect in ('short','nonperiodic','gap','duplicate','too_few','one_window','cross_unit'):
            with self.subTest(defect=defect):
                records=time_bootstrap_records();kwargs=dict(block_hours=24,step_hours=6,period_hours=24)
                if defect=='short':records['a0']['target_times']=['2020-01-03T00:00:00Z']
                elif defect=='nonperiodic':kwargs['block_hours']=18
                elif defect=='gap':del records['a3']
                elif defect=='duplicate':records['a1']['origin']=records['a0']['origin']
                elif defect=='too_few':records={k:v for k,v in records.items() if k=='a0'}
                elif defect=='one_window':kwargs=dict(block_hours=24,step_hours=24,period_hours=24)
                else:records['a0']['unit']='USD'
                with self.assertRaises(ValueError):
                    self.p.make_bootstrap_plan(records,kind='moving_block',**kwargs)

    def test_reloaded_plan_binds_indices_and_generator_does_not_materialize_all_replicates(self):
        plan=self.p.make_bootstrap_plan(time_bootstrap_records(),kind='moving_block',
            block_hours=24,step_hours=6,period_hours=24)
        restored=json.loads(json.dumps(plan));stream=self.p.bootstrap_samples(restored)
        self.assertIs(iter(stream),stream)
        self.assertEqual(next(stream),next(self.p.bootstrap_samples(plan)))
        restored['strata'][0]['blocks'][0][0]=7
        with self.assertRaisesRegex(ValueError,'hash'):
            next(self.p.bootstrap_samples(restored))


def strength_fixture(root,evaluator):
    """Write synthetic, independently scored nine-run / two-family matrix."""
    records={};targets=[];runs=[]
    for family,unit in [('BTC','USD'),('AULF','MW')]:
        for i in range(2):
            rid=f'{family}-{i}';times=[f'2020-01-{i+2:02d}T00:00:00Z']
            records[rid]=dict(task=family,unit=unit,entity_id=family,group_id=rid,
                origin=f'2020-01-{i+1:02d}T00:00:00Z',target_times=times,variable_ids=['y'],
                input_sha256=str(i+1)*64,history_scale=[1.],mase_scale=[1.])
            targets.append(dict(record_id=rid,target_times=times,values=[[100.]],mask=[[True]]))
    y=root/'targets.jsonl';y.write_text(''.join(json.dumps(row)+'\n' for row in targets))
    for seed in [17,29,43]:
        for arm,median in [('FULL',5.),('ORDINARY_ESM',0.),('NUMERIC_STRONG',2.)]:
            checkpoint=hashlib.sha256(f'{seed}-{arm}'.encode()).hexdigest()
            predictions=[dict(record_id=rid,input_sha256=meta['input_sha256'],checkpoint_sha256=checkpoint,
                target_times=meta['target_times'],variable_ids=['y'],quantiles=[[[median]]*3])
                for rid,meta in records.items()]
            p=root/f'{seed}-{arm}.jsonl';p.write_text(''.join(json.dumps(row)+'\n' for row in predictions))
            ep=dict(schema='fixed-evidence-evaluation-v1',split='TUNE',levels=[.1,.5,.9],records=records,
                    predictions_sha256=file_sha(p),targets_sha256=file_sha(y),checkpoint_sha256=checkpoint)
            receipt=evaluator.evaluate_predictions(p,y,ep)
            runs.append(dict(seed=seed,arm=arm,receipt=receipt,diagnostics=dict(nonfinite_count=0,
                persistent_saturation=False,fabricated_missingness=False)))
    protocol=dict(schema='fixed-evidence-strength-v1',split='TUNE',records=records,
        levels=ep['levels'],targets_sha256=file_sha(y),panel_sha256=receipt['panel_sha256'],
        evaluator_sha256=receipt['evaluator_sha256'],
        early_record_ids=['BTC-0','AULF-0'],late_record_ids=['BTC-1','AULF-1'])
    return dict(runs=runs),protocol


class StrengthDecisionTests(unittest.TestCase):
    def setUp(self):
        self.p=importlib.import_module('timeline_v2.fixed_evidence.evaluation')
        self.assertTrue(callable(getattr(self.p,'decide_strength',None)),
                        'matched-receipt strength decision is missing')

    def test_hand_calculated_gains_do_not_authorize_formal_experiments(self):
        with tempfile.TemporaryDirectory() as d:
            metrics,protocol=strength_fixture(Path(d),self.p)
            result=self.p.decide_strength(metrics,protocol)
            self.assertTrue(result['passed'])
            self.assertAlmostEqual(result['gain_vs_ordinary'],.05)
            self.assertAlmostEqual(result['gain_vs_numeric_strong'],1.-95./98.)
            self.assertFalse(result['formal_experiments_allowed'])
            self.assertEqual(result['action'],'eligible_for_receipt_authentication')

    def test_strength_rejects_missing_runs_wrong_panels_versions_and_temporal_partitions(self):
        for defect in ('missing','duplicate','split','panel','evaluator','record','group','partition','time'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as d:
                metrics,protocol=strength_fixture(Path(d),self.p);receipt=metrics['runs'][0]['receipt']
                if defect=='missing':metrics['runs'].pop()
                elif defect=='duplicate':metrics['runs'].append(metrics['runs'][0])
                elif defect=='split':protocol['split']='FINAL_TEST'
                elif defect=='panel':receipt['panel_sha256']='b'*64
                elif defect=='evaluator':receipt['evaluator_sha256']='c'*64
                elif defect=='record':del receipt['per_record']['BTC-0']
                elif defect=='group':receipt['per_record']['BTC-0']['group_id']='other'
                elif defect=='partition':protocol['late_record_ids'].append('BTC-0')
                else:protocol['early_record_ids'],protocol['late_record_ids']=protocol['late_record_ids'],protocol['early_record_ids']
                with self.assertRaises(ValueError):self.p.decide_strength(metrics,protocol)

    def test_bad_diagnostics_or_measured_regression_cannot_pass_on_good_headline_mae(self):
        for defect in ('nonfinite_count','persistent_saturation','fabricated_missingness','regression'):
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as d:
                metrics,protocol=strength_fixture(Path(d),self.p)
                if defect=='regression':
                    for run in metrics['runs']:
                        if run['arm']=='FULL':
                            for row in run['receipt']['per_record'].values():row['mae']=110.
                else:metrics['runs'][0]['diagnostics'][defect]=1 if defect=='nonfinite_count' else True
                result=self.p.decide_strength(metrics,protocol)
                self.assertFalse(result['passed']);self.assertFalse(result['formal_experiments_allowed'])


if __name__=='__main__':unittest.main()
