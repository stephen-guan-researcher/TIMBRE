"""Shared training mechanics on explicit synthetic forecasting tensors."""
from copy import deepcopy
import importlib
import importlib.util
import hashlib
import json
import random
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import numpy as np
from torch import nn

from timeline_v2.fixed_evidence.losses import forecast_loss
from timeline_v2.fixed_evidence.types import ForecastOutput,TrainTargets


def run_fixture(root):
    from tests.test_fixed_evidence_data import fixture_objects,publish_fixture,file_hash
    from tests.test_chronos2_patch_text_fusion import backbone
    data=root/'bundle';data.mkdir();publish_fixture(data,fixture_objects(data))
    snapshot=root/'numeric';backbone().save_pretrained(snapshot,safe_serialization=True)
    return data,dict(arm='FULL',text_dim=4,width=8,heads=2,u_dim=4),dict(
        schema='fixed-evidence-run-v1',phase='smoke',seed=17,device='cpu',max_updates=4,
        effective_batch_size=2,lr=1e-4,weight_decay=.01,train_ids=['a:1','b:1'],tune_ids=['a:2','b:2'],
        context_buckets=[16,32,64],
        numeric_snapshot=dict(path=str(snapshot),revision='chronos-fixed',
            files={n:file_hash(snapshot/n) for n in ('config.json','model.safetensors')}),
        metrics={rid:dict(unit='MW',mase_fit_record_id=rid[0]+':1',mase_lag=1) for rid in ('a:2','b:2')})


class BundleRunTests(unittest.TestCase):
    def setUp(self):
        self.p=importlib.import_module('timeline_v2.fixed_evidence.experiment')
        self.assertTrue(hasattr(self.p,'train_run'),'bundle-to-run orchestration missing')
        torch.set_num_threads(2)

    def test_saved_predictions_recompute_and_output_is_exclusive(self):
        from tests.test_fixed_evidence_data import file_hash
        from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root)
            (data/'FINAL_TEST_TARGETS.jsonl').unlink()
            result=self.p.train_run(data,model,config,root/'run')
            self.assertEqual(result['status'],'completed')
            self.assertEqual(result['progress']['updates'],4)
            self.assertEqual(result['progress']['valid_groups'],8)
            self.assertEqual(result['roles']['step0']['updates'],0)
            self.assertEqual(result['roles']['last']['updates'],4)
            self.assertFalse(result['formal_experiments_allowed'])
            last=result['roles']['last'];receipt=json.loads(Path(last['evaluation']['path']).read_text())
            protocol=json.loads(Path(last['protocol']['path']).read_text())
            recalculated=evaluate_predictions(Path(last['predictions']['path']),Path(result['targets']['path']),protocol)
            self.assertEqual(receipt,recalculated)
            self.assertEqual(protocol['records']['a:2']['mase_scale'],[1.0])
            self.assertEqual(protocol['checkpoint_sha256'],last['adapter']['sha256'])
            self.assertGreater(result['resources']['wall_seconds'],0)
            self.assertEqual(result['tokens']['train']['label_points'],16)
            before=file_hash(root/'run/RESULT.json')
            with self.assertRaises(FileExistsError):self.p.train_run(data,model,config,root/'run')
            self.assertEqual(file_hash(root/'run/RESULT.json'),before)

    def test_new_resume_segment_matches_continuous_without_mutating_parent(self):
        self.check_segment_resume('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_mps_segment_resume_matches_continuous_with_saved_tune_evaluation(self):
        self.check_segment_resume('mps')

    def check_segment_resume(self,device):
        from tests.test_fixed_evidence_data import file_hash
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root)
            config['device']=device
            continuous=self.p.train_run(data,model,config,root/'continuous')
            partial=self.p.train_run(data,model,config,root/'partial',stop_after=2)
            parent=root/'partial/RESULT.json';parent_sha=file_hash(parent)
            resumed=self.p.train_run(data,model,config,root/'resumed',resume=dict(path=str(parent),sha256=parent_sha))
            self.assertEqual(partial['status'],'interrupted')
            self.assertEqual(resumed['progress'],continuous['progress'])
            def state(result):
                return torch.load(result['roles']['last']['checkpoint']['path'],weights_only=True)['parameters']
            for name,value in state(continuous).items():
                torch.testing.assert_close(state(resumed)[name],value,rtol=0,atol=0)
            self.assertEqual(file_hash(parent),parent_sha)
            self.assertEqual(resumed['roles']['step0'],partial['roles']['step0'])

    def test_changed_snapshot_or_unaccepted_bundle_refused_before_updates(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root)
            (root/'numeric/model.safetensors').write_bytes(b'drift')
            with self.assertRaisesRegex(ValueError,'hash'):
                self.p.train_run(data,model,config,root/'bad')
            self.assertFalse((root/'bad').exists())
            manifest=data/'BUNDLE_MANIFEST.json';value=json.loads(manifest.read_text());value['status']='pending'
            manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'accepted'):
                self.p.train_run(data,model,config,root/'pending')

    def test_resume_reloads_bundle_identity_instead_of_trusting_old_object(self):
        from tests.test_fixed_evidence_data import file_hash
        from timeline_v2.fixed_evidence.data import load_bundle
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root);bundle=load_bundle(data)
            self.p.train_run(bundle,model,config,root/'partial',stop_after=2)
            parent=root/'partial/RESULT.json';reference=dict(path=str(parent),sha256=file_hash(parent))
            (data/'FIT_TARGETS.jsonl').write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'hash'):
                self.p.train_run(bundle,model,config,root/'bad',resume=reference)

    def test_final_panel_and_develop_cli_refuse_before_opening_data(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root);config['evaluation_split']='FINAL_TEST'
            with self.assertRaisesRegex(PermissionError,'FINAL_TEST'):
                self.p.train_run(root/'missing',model,config,root/'bad')
            request=root/'request.json';request.write_text(json.dumps(dict(model_config=model,run_config=config)))
            run=subprocess.run([sys.executable,'scripts/fixed_evidence.py','develop',
                '--bundle',str(root/'missing'),'--config',str(request),'--output',str(root/'bad')],
                cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True)
            self.assertEqual(run.returncode,2)
            self.assertIn('FINAL_TEST',run.stderr)
            self.assertNotIn('No such file',run.stderr)

    def test_cli_smoke_uses_declared_width_default_and_saves_result(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root)
            model.pop('width');config['max_updates']=1
            request=root/'request.json';request.write_text(json.dumps(dict(model_config=model,run_config=config)))
            run=subprocess.run([sys.executable,'scripts/fixed_evidence.py','smoke','--bundle',str(data),
                '--config',str(request),'--output',str(root/'run')],
                cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            result=json.loads(run.stdout)
            self.assertEqual(result['model_config']['width'],64)
            self.assertEqual(result['progress']['updates'],1)
            self.assertEqual(json.loads((root/'run/RESULT.json').read_text()),result)

    def test_wall_clock_includes_preflight_snapshot_verification(self):
        from timeline_v2.fixed_evidence import runner
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root);config['max_updates']=1
            clock=[0.];original=runner._snapshot
            def timed_snapshot(*args):
                clock[0]+=10.
                return original(*args)
            # A deterministic external clock isolates preflight I/O from CPU
            # load; it does not replace model, data, optimizer or artifacts.
            with patch.object(runner,'_snapshot',timed_snapshot),patch.object(runner.time,'perf_counter',lambda:clock[0]):
                result=self.p.train_run(data,model,config,root/'run')
            self.assertGreater(clock[0],0)
            self.assertEqual(result['resources']['wall_seconds'],clock[0])

    def test_mase_reference_cannot_use_tune_and_adapted_numeric_is_not_silently_native(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data,model,config=run_fixture(root)
            config['metrics']['a:2']['mase_fit_record_id']='a:2'
            with self.assertRaisesRegex(ValueError,'FIT'):
                self.p.train_run(data,model,config,root/'bad')
            config['metrics']['a:2']['mase_fit_record_id']='a:1'
            manifest=data/'BUNDLE_MANIFEST.json';value=json.loads(manifest.read_text())
            value['numeric']['adapter_revision']='fixed-other';manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'native'):
                self.p.train_run(data,model,config,root/'bad-adapter')


class TinyForecaster(nn.Module):
    """Two genuine learnable forecast paths, not a mocked optimizer."""
    def __init__(self):
        super().__init__()
        self.weights=nn.Parameter(torch.tensor([.2,.3],dtype=torch.float64))
        self.fixed=nn.Parameter(torch.tensor(2.,dtype=torch.float64),requires_grad=False)

    def forward(self,evidence,cache):
        median=evidence.features*self.weights[0]
        quantiles=torch.stack([median-.2,median,median+.2],dim=2)
        suggestion=evidence.features*self.weights[1]
        advice=torch.stack([suggestion,suggestion+2.],dim=-1)
        return ForecastOutput(quantiles,median,advice,evidence.advice_mask,
            {'advice_loss_enabled':True},evidence.record_ids)


def microbatch(indices,*,unlabelled=False):
    features=torch.tensor([1.,2.,-1.,1.,3.],dtype=torch.float64)[indices].reshape(-1,1,1)
    values=torch.tensor([3.,-1.,2.,4.,0.],dtype=torch.float64)[indices].reshape(-1,1,1)
    support=torch.tensor([True,False,True,True,True])[indices].reshape(-1,1,1,1).expand(-1,1,1,2)
    ids=tuple(f'r{i}' for i in indices)
    return SimpleNamespace(
        evidence=SimpleNamespace(features=features,advice_mask=support,record_ids=ids),
        cache=SimpleNamespace(scale=torch.ones_like(features)),
        targets=TrainTargets(values,torch.full_like(values,not unlabelled,dtype=torch.bool),ids))


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_evidence.experiment'),
                             'shared complete-group training mechanics are missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.experiment')
        self.config={'levels':[.1,.5,.9]}

    def test_short_last_microbatch_matches_full_batch_with_unequal_advice_coverage(self):
        full=TinyForecaster();split=deepcopy(full);batch=microbatch([0,1,2,3,4])
        full_optimizer=torch.optim.AdamW([full.weights],lr=.03,weight_decay=.01)
        split_optimizer=torch.optim.AdamW([split.weights],lr=.03,weight_decay=.01)
        out=full(batch.evidence,batch.cache)
        loss=forecast_loss(out,batch.targets,batch.cache.scale,self.config)
        loss.backward();torch.nn.utils.clip_grad_norm_([full.weights],1.,error_if_nonfinite=True)
        expected_gradient=full.weights.grad.clone();full_optimizer.step()
        result=self.p.accumulated_update(split,split_optimizer,
            [microbatch([0,1]),microbatch([2,3]),microbatch([4])],self.config)
        torch.testing.assert_close(split.weights.grad,expected_gradient,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(split.weights,full.weights,rtol=1e-12,atol=1e-12)
        self.assertEqual((result['valid_groups'],result['advice_groups'],result['skipped_groups']),(5,4,0))
        self.assertAlmostEqual(result['loss'],float(loss.detach()),places=12)
        self.assertTrue(result['updated']);self.assertIsNone(split.fixed.grad)

    def test_unlabelled_microbatches_do_not_advance_optimizer_or_decay_weights(self):
        model=TinyForecaster();initial=model.weights.detach().clone()
        optimizer=torch.optim.AdamW([model.weights],lr=.1,weight_decay=.1)
        result=self.p.accumulated_update(model,optimizer,[microbatch([0,1,2],unlabelled=True)],self.config)
        self.assertFalse(result['updated']);self.assertEqual(result['skipped_groups'],3)
        self.assertIsNone(result['loss']);self.assertEqual(len(optimizer.state),0)
        torch.testing.assert_close(model.weights,initial,rtol=0,atol=0)

    def test_unlabelled_group_does_not_dilute_a_valid_update(self):
        a=TinyForecaster();b=deepcopy(a)
        oa=torch.optim.SGD([a.weights],lr=.1);ob=torch.optim.SGD([b.weights],lr=.1)
        self.p.accumulated_update(a,oa,[microbatch([0,1])],self.config)
        result=self.p.accumulated_update(b,ob,[microbatch([0,1]),microbatch([2],unlabelled=True)],self.config)
        torch.testing.assert_close(a.weights,b.weights,rtol=0,atol=0)
        self.assertEqual(result['skipped_groups'],1)

    def test_duplicate_groups_or_frozen_optimizer_membership_fail_before_update(self):
        for defect in ('duplicate','frozen'):
            with self.subTest(defect=defect):
                model=TinyForecaster();initial=model.weights.detach().clone()
                params=[model.weights] if defect=='duplicate' else list(model.parameters())
                optimizer=torch.optim.AdamW(params,lr=.1)
                batches=[microbatch([0,1]),microbatch([1,2])] if defect=='duplicate' else [microbatch([0])]
                with self.assertRaises(ValueError):self.p.accumulated_update(model,optimizer,batches,self.config)
                torch.testing.assert_close(model.weights,initial,rtol=0,atol=0)
                self.assertEqual(len(optimizer.state),0)

    def test_accumulation_reaches_actual_fusion_and_advice_paths_without_base_gradients(self):
        from tests.test_fixed_evidence_cache import model,multivariate_fixture
        from timeline_v2.fixed_evidence.cache import encode_numeric
        from timeline_v2.fixed_evidence.data import build_evidence
        from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster
        with tempfile.TemporaryDirectory() as d:
            bundle=multivariate_fixture(Path(d));base=model()
            evidence=build_evidence(bundle,['a:1','b:1']);cache=encode_numeric(base,evidence)
            config=dict(arm='FULL',text_dim=4,width=8,heads=2,u_dim=4)
            torch.manual_seed(13);whole=FixedEvidenceForecaster(base,config)
            torch.manual_seed(13);split=FixedEvidenceForecaster(base,config)
            full_params=[p for p in whole.parameters() if p.requires_grad]
            split_params=[p for p in split.parameters() if p.requires_grad]
            full_opt=torch.optim.SGD(full_params,lr=.003);split_opt=torch.optim.SGD(split_params,lr=.003)
            values=whole(evidence,cache).median.detach()+1.
            target=TrainTargets(values,torch.ones_like(values,dtype=torch.bool),evidence.record_ids)
            batches=[]
            for i,rid in enumerate(evidence.record_ids):
                e=build_evidence(bundle,[rid]);c=encode_numeric(base,e)
                batches.append(SimpleNamespace(evidence=e,cache=c,targets=TrainTargets(
                    values[i:i+1],target.mask[i:i+1],(rid,))))
            for _ in range(2):
                full_opt.zero_grad(set_to_none=True)
                loss=forecast_loss(whole(evidence,cache),target,cache.scale,self.config)
                loss.backward();torch.nn.utils.clip_grad_norm_(full_params,1.,error_if_nonfinite=True)
                result=self.p.accumulated_update(split,split_opt,batches,self.config)
                self.assertTrue(result['updated']);self.assertEqual(result['valid_groups'],2)
                for a,b in zip(full_params,split_params):
                    self.assertEqual(a.grad is None,b.grad is None)
                    if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,rtol=1e-4,atol=5e-6)
                full_opt.step()
                for a,b in zip(full_params,split_params):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
                self.assertTrue(all(p.grad is None for p in base.backbone.parameters()))
                self.assertGreater(float(split.fusion.output.weight.grad.abs().sum()),0.)


class StochasticForecaster(TinyForecaster):
    def forward(self,evidence,cache):
        # All three RNGs affect a real prediction, so restored RNG state is
        # checked through actual optimization, not just RNG getter equality.
        factor=.8+.1*random.random()+.1*float(np.random.random())
        features=evidence.features*factor*torch.rand_like(evidence.features)
        return super().forward(SimpleNamespace(features=features,advice_mask=evidence.advice_mask,
                                               record_ids=evidence.record_ids),cache)


def training_identity():
    return dict(code_sha256='a'*64,data_sha256='b'*64,protocol_sha256='c'*64)


def metric_identity():
    return dict(panel_sha256='d'*64,evaluator_sha256='e'*64,targets_sha256='f'*64)


class TrainingSessionTests(unittest.TestCase):
    def setUp(self):
        self.p=importlib.import_module('timeline_v2.fixed_evidence.experiment')
        self.assertTrue(callable(getattr(self.p,'TrainingSession',None)),
                        'budgeted resumable training session is missing')

    def session(self,**kwargs):
        config=dict(model=StochasticForecaster(),record_ids=[f'r{i}' for i in range(5)],
            identity=training_identity(),max_updates=8,phase='develop',seed=17,effective_batch_size=2,
            lr=.003,weight_decay=.01,levels=[.1,.5,.9])
        config.update(kwargs)
        return self.p.TrainingSession(**config)

    @staticmethod
    def batches(ids):
        return [microbatch([int(rid[1:])]) for rid in ids]

    def test_sampler_keeps_short_epoch_tail_and_restores_exact_future_order(self):
        session=self.session();first=[session.sampler.next_batch() for _ in range(3)]
        self.assertEqual([len(x) for x in first],[2,2,1])
        self.assertEqual(sorted(r for batch in first for r in batch),[f'r{i}' for i in range(5)])
        saved=json.loads(json.dumps(session.sampler.state_dict()))
        expected=[session.sampler.next_batch() for _ in range(7)]
        restored=self.session().sampler;restored.load_state_dict(saved)
        self.assertEqual([restored.next_batch() for _ in range(7)],expected)
        for defect in ('members','cursor','order'):
            state=deepcopy(saved)
            if defect=='members':state['record_ids'][0]='other'
            elif defect=='cursor':state['cursor']=999
            else:state['order'][0]=state['order'][1]
            with self.assertRaises(ValueError):restored.load_state_dict(state)

    def test_checkpoint_resume_matches_uninterrupted_weights_optimizer_rng_and_sampling(self):
        with tempfile.TemporaryDirectory() as d:
            continuous=self.session()
            expected=[continuous.step(self.batches) for _ in range(8)]
            final_weights=continuous.model.weights.detach().clone()
            expected_momentum=continuous.optimizer.state[continuous.model.weights]['exp_avg'].clone()
            interrupted=self.session()
            first=[interrupted.step(self.batches) for _ in range(3)]
            path=Path(d)/'step3.pt';saved=interrupted.save_checkpoint(path)
            random.random();np.random.random(17);torch.rand(23)
            resumed=self.session()
            resumed.load_checkpoint(path,expected_sha256=saved['sha256'])
            tail=[resumed.step(self.batches) for _ in range(5)]
            self.assertEqual(first+tail,expected)
            torch.testing.assert_close(resumed.model.weights,final_weights,rtol=0,atol=0)
            torch.testing.assert_close(resumed.optimizer.state[resumed.model.weights]['exp_avg'],
                                       expected_momentum,rtol=0,atol=0)
            self.assertEqual(resumed.progress,continuous.progress)
            self.assertEqual(resumed.scheduler.state_dict(),continuous.scheduler.state_dict())

    def test_max_updates_and_phase_caps_refuse_before_sampling_or_parameter_changes(self):
        with self.assertRaises(ValueError):self.session(max_updates=2049)
        with self.assertRaises(ValueError):self.session(max_updates=129,phase='smoke')
        with self.assertRaises(ValueError):self.session(phase='formal')  # Separate frozen-run gate, not a dev override.
        session=self.session(max_updates=2)
        session.step(self.batches);session.step(self.batches)
        weights=session.model.weights.detach().clone();sampler=deepcopy(session.sampler.state_dict())
        with self.assertRaisesRegex(ValueError,'budget'):session.step(self.batches)
        torch.testing.assert_close(session.model.weights,weights,rtol=0,atol=0)
        self.assertEqual(session.sampler.state_dict(),sampler)

    def test_tune_only_selection_preserves_earlier_best_on_ties(self):
        session=self.session(max_updates=512)
        def evaluation(ratio,split='TUNE'):
            return dict(**metric_identity(),split=split,by_task={
                'BTC':dict(unit='USD',groups=2,group_macro={'mae':100.*ratio}),
                'AULF':dict(unit='MW',groups=3,group_macro={'mae':2.*ratio})})
        reference={'BTC':dict(unit='USD',mae=100.),'AULF':dict(unit='MW',mae=2.)}
        self.assertTrue(session.observe(evaluation(1.),reference))
        self.assertEqual(session.progress['best_step'],0)
        for _ in range(128):session.step(self.batches)
        self.assertFalse(session.observe(evaluation(1.),reference))
        self.assertEqual(session.progress['best_step'],0)
        self.assertEqual(session.progress['bad_evaluations'],1)
        with self.assertRaises(ValueError):session.observe(evaluation(.1,'FINAL_TEST'),reference)
        with self.assertRaises(ValueError):session.observe(evaluation(.1),{'BTC':reference['BTC']})
        with self.assertRaises(ValueError):session.observe(evaluation(.1),dict(reference,AULF=dict(unit='USD',mae=2.)))
        for _ in range(128):session.step(self.batches)
        self.assertTrue(session.observe(evaluation(.9),reference))
        self.assertEqual(session.progress['best_step'],256)
        self.assertEqual(session.progress['bad_evaluations'],0)

    def test_resume_rejects_code_data_schedule_frozen_model_or_bytes_drift_before_loading(self):
        with tempfile.TemporaryDirectory() as d:
            session=self.session();session.step(self.batches)
            path=Path(d)/'state.pt';receipt=session.save_checkpoint(path)
            for defect in ('code','data','schedule','frozen','bytes'):
                with self.subTest(defect=defect):
                    identity=training_identity()
                    if defect in ('code','data'):identity[defect+'_sha256']='f'*64
                    candidate=self.session(identity=identity,max_updates=7 if defect=='schedule' else 8)
                    if defect=='frozen':candidate.model.fixed.data.add_(1.)
                    initial=candidate.model.weights.detach().clone()
                    selected=path
                    if defect=='bytes':
                        selected=Path(d)/'corrupt.pt';selected.write_bytes(path.read_bytes()+b'corrupt')
                    with self.assertRaises(ValueError):candidate.load_checkpoint(selected,expected_sha256=receipt['sha256'])
                    torch.testing.assert_close(candidate.model.weights,initial,rtol=0,atol=0)
                    self.assertEqual(len(candidate.optimizer.state),0)

    def test_checkpoint_is_exclusive_and_unlabelled_steps_do_not_advance_scheduler(self):
        with tempfile.TemporaryDirectory() as d:
            session=self.session();initial_lr=session.optimizer.param_groups[0]['lr']
            result=session.step(lambda ids:[microbatch([int(r[1:]) for r in ids],unlabelled=True)])
            self.assertFalse(result['updated']);self.assertEqual(session.progress['updates'],0)
            self.assertEqual(session.optimizer.param_groups[0]['lr'],initial_lr)
            self.assertEqual(session.progress['skipped_groups'],2)
            path=Path(d)/'step0.pt';receipt=session.save_checkpoint(path)
            before=path.read_bytes()
            with self.assertRaises(FileExistsError):session.save_checkpoint(path)
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(receipt['sha256'],hashlib.sha256(before).hexdigest())

    def test_warmup_and_cosine_schedule_have_fixed_end_and_cannot_extend_on_resume(self):
        session=self.session(max_updates=100,lr=.01)
        self.assertAlmostEqual(session.optimizer.param_groups[0]['lr'],.002)
        for _ in range(4):session.step(self.batches)
        self.assertAlmostEqual(session.optimizer.param_groups[0]['lr'],.01)
        for _ in range(96):session.step(self.batches)
        self.assertEqual(session.optimizer.param_groups[0]['lr'],0.)
        self.assertEqual(session.scheduler.state_dict()['completed_updates'],100)

    def test_checkpoint_binds_upstream_revision_not_only_equal_frozen_weights(self):
        with tempfile.TemporaryDirectory() as d:
            a=StochasticForecaster();a.fixed_evidence_identity={'model_revision':'original'}
            first=self.session(model=a);first.step(self.batches)
            path=Path(d)/'tagged.pt';receipt=first.save_checkpoint(path)
            b=StochasticForecaster();b.fixed_evidence_identity={'model_revision':'other'}
            second=self.session(model=b)
            with self.assertRaisesRegex(ValueError,'identity'):
                second.load_checkpoint(path,expected_sha256=receipt['sha256'])

    def test_four_non_improving_tune_evaluations_stop_further_updates(self):
        session=self.session(max_updates=1024)
        metrics=dict(**metric_identity(),split='TUNE',by_task={'fixture':dict(unit='MW',groups=2,group_macro={'mae':2.})})
        reference={'fixture':dict(unit='MW',mae=2.)}
        session.observe(metrics,reference)
        for block in range(4):
            for _ in range(128):session.step(self.batches)
            session.observe(metrics,reference)
            self.assertEqual(session.progress['stopped'],block==3)
        self.assertEqual(session.progress['best_step'],0)
        with self.assertRaisesRegex(ValueError,'early-stopping'):session.step(self.batches)

    def _actual_forecaster_resume(self,device):
        from tests.test_fixed_evidence_cache import model
        from tests.test_fixed_evidence_data import fixture_objects,publish_fixture
        from timeline_v2.fixed_evidence.cache import encode_numeric
        from timeline_v2.fixed_evidence.data import build_batch,load_bundle
        from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);publish_fixture(root,fixture_objects(root));bundle=load_bundle(root);base=model().to(device)
            prepared={}
            for rid in ['a:1','b:1']:
                e,y=build_batch(bundle,[rid]);prepared[rid]=SimpleNamespace(evidence=e,targets=y,cache=encode_numeric(base,e))
            def session():
                torch.manual_seed(13)
                forecaster=FixedEvidenceForecaster(base,dict(arm='FULL',text_dim=4,width=8,heads=2,u_dim=4)).to(device)
                return self.session(model=forecaster,record_ids=['a:1','b:1'],effective_batch_size=1,max_updates=4)
            def batches(ids):return [prepared[rid] for rid in ids]
            whole=session();expected=[whole.step(batches) for _ in range(4)]
            final={k:p.detach().clone() for k,p in whole.named_trainable.items()}
            part=session();first=[part.step(batches) for _ in range(2)]
            path=root/'actual-model-step2.pt';saved=part.save_checkpoint(path)
            payload=torch.load(path,weights_only=True)
            self.assertFalse(any(k.startswith('backbone.') for k in payload['parameters']))
            resumed=session();resumed.load_checkpoint(path,expected_sha256=saved['sha256'])
            self.assertEqual(first+[resumed.step(batches) for _ in range(2)],expected)
            for name,p in resumed.named_trainable.items():torch.testing.assert_close(p,final[name],rtol=0,atol=0)
            self.assertTrue(all(p.grad is None for p in base.backbone.parameters()))

    def test_actual_fixed_forecaster_checkpoint_resumes_on_cpu_without_loading_base_weights(self):
        self._actual_forecaster_resume('cpu')

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_actual_fixed_forecaster_checkpoint_resumes_exactly_on_mps(self):
        self._actual_forecaster_resume('mps')

    def test_checkpoint_selection_cannot_change_validation_panel_or_freeze_it_after_training(self):
        metrics=dict(**metric_identity(),split='TUNE',by_task={
            'fixture':dict(unit='MW',groups=2,group_macro={'mae':2.})})
        reference={'fixture':dict(unit='MW',mae=2.)}
        session=self.session(max_updates=512);session.observe(metrics,reference)
        for _ in range(128):session.step(self.batches)
        for field in metric_identity():
            with self.subTest(field=field):
                changed=deepcopy(metrics);changed[field]='1'*64
                with self.assertRaisesRegex(ValueError,'evaluation identity'):
                    session.observe(changed,reference)
        other=self.session(max_updates=512)
        for _ in range(128):other.step(self.batches)
        with self.assertRaisesRegex(ValueError,'step zero'):other.observe(metrics,reference)


if __name__=='__main__':unittest.main()
