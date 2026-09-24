"""One-shot development adapter: real model mechanics, synthetic data only."""
from copy import deepcopy
import importlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tests.test_fixed_evidence_data import fixture_objects


class OneShotTests(unittest.TestCase):
    def setUp(self):
        from timeline_v2 import fixed_evidence
        self.assertTrue((Path(fixed_evidence.__file__).parent/'one_shot.py').exists(),
                        'one-shot development adapter is missing')
        self.p = importlib.import_module('timeline_v2.fixed_evidence.one_shot')
        torch.set_num_threads(2)

    def record(self):
        return dict(record_id='r', input_sha256='a'*64, family='BTC', split='FIT',
                    request=dict(forecast_offsets_hours=[24,48], texts=[dict(source_id='s')]))

    def test_boundary_purge_uses_clocks_not_labels_and_keeps_tune_unchanged(self):
        self.assertTrue(hasattr(self.p,'temporal_training_panel'),'clock-only training embargo is missing')
        def row(rid,split,origin,end,entity='a'):
            return dict(record_id=rid,split=split,family='fixture',entity_id=entity,
                        request=dict(origin=origin),target_times=[end])
        rows=[row('safe','FIT','2020-01-01T00:00:00Z','2020-01-30T00:00:00Z'),
              row('equal','FIT','2020-01-20T00:00:00Z','2020-02-01T00:00:00Z'),
              row('cross','FIT','2020-01-25T00:00:00Z','2020-02-03T00:00:00Z'),
              row('tune','TUNE','2020-02-01T00:00:00Z','2020-02-04T00:00:00Z'),
              row('separate','FIT','2020-02-02T00:00:00Z','2020-02-04T00:00:00Z','b')]
        original=deepcopy(rows);ids,excluded=self.p.temporal_training_panel(rows)
        self.assertEqual(ids,['safe','separate'])
        self.assertEqual(set(excluded),{'equal','cross'})
        self.assertEqual(rows,original)

    def attempt(self, model, values, *, state='completed'):
        return dict(record_id='r', input_sha256='a'*64, status=state, model_id=model,
            family='BTC', split='FIT', reference_sha256='b'*64,
            receipt=dict(opinion=dict(points=[dict(hour=h, status='valid' if v is not None else 'abstain',
                direction='neutral' if v == 0 else 'down' if v is not None and v < 0 else 'up',
                strength=abs(v) if v is not None else None) for h,v in zip([24,48],values)])))

    def test_vote_mean_distinguishes_cancellation_neutral_abstention_and_missing(self):
        r=self.record(); rows=[self.attempt('a',[.8,0]),self.attempt('b',[-.8,None])]
        s=self.p.score_view(r,rows,[],reference_sha256='b'*64,reference=[100,101])
        self.assertEqual(s['values'],[[0.,1.],[0.,.5]])
        self.assertEqual(s['status'],['inferred','neutral'])
        self.assertEqual(s['reference_mask'],[True,True])
        missing=self.p.score_view(r,[],[],reference_sha256='b'*64,reference=[100,101])
        self.assertEqual(missing['status'],['missing','missing'])
        unknown=self.p.score_view(r,[self.attempt('a',[None,None])],[],reference_sha256='b'*64,reference=[100,101])
        self.assertEqual(unknown['status'],['unknown','unknown'])
        self.assertEqual(unknown['values'],[[None,0.],[None,0.]])

    def test_old_native_fallback_preserves_missing_reference_and_never_uses_calendar(self):
        old=dict(record_id='r',input_sha256='a'*64,status='scored',family='BTC',split='train_fit',
            score=dict(forecast_impacts=[dict(offset_hours=24,status='supported',score=.25,confidence=.3),
                                       dict(offset_hours=48,status='unknown',score=0.,confidence=0.)],
                       calendar_impacts=[dict(offset_hours=48,status='supported',score=.9,confidence=.8)]))
        s=self.p.score_view(self.record(),[],[old],reference_sha256='b'*64,reference=[100,101])
        self.assertEqual(s['values'],[[.25,1.],[None,0.]])
        self.assertEqual(s['status'],['inferred','unknown'])
        self.assertEqual(s['reference_mask'],[False,False])
        self.assertEqual(s['reference'],[None,None])
        old['input_sha256']='c'*64
        self.assertEqual(self.p.score_view(self.record(),[],[old],reference_sha256='b'*64,reference=[100,101])['status'],['missing','missing'])

    def test_current_identity_duplicates_and_wrong_geometry_fail_closed(self):
        for mutate in ('reference','duplicate','hours'):
            a=self.attempt('a',[.2,0]);rows=[a]
            if mutate=='reference':a['reference_sha256']='c'*64
            if mutate=='duplicate':rows.append(deepcopy(a))
            if mutate=='hours':a['receipt']['opinion']['points'][0]['hour']=25
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):
                self.p.score_view(self.record(),rows,[],reference_sha256='b'*64,reference=[100,101])

    def test_text_budget_keeps_all_sources_and_original_order_without_labels(self):
        ids=self.p.token_indices([list(range(6)),list(range(6,9))],5)
        self.assertEqual(ids,[0,2,5,6,8])
        self.assertEqual(self.p.token_indices([list(range(3)),[3]],10),[0,1,2,3])
        with self.assertRaises(ValueError):self.p.token_indices([[0],[1],[2]],2)

    def components(self, root):
        o=fixture_objects(root)
        records=[r for r in o['records'] if r['split']!='FINAL_TEST']
        selected={r['record_id'] for r in records}
        targets={t['record_id']:t for s in ('FIT','TUNE') for t in o['targets'][s]}
        memories={m['record_id']:m for m in o['memories'] if m['record_id'] in selected}
        scores={}
        for r in records:
            n=len(r['target_times'])
            scores[r['record_id']]=dict(source_set=[r['request']['texts'][0]['source_id']],
                hours=r['request']['forecast_offsets_hours'],values=[[None,None]]*n,
                status=['missing']*n,reference=[None]*n,reference_mask=[False]*n)
        return dict(records=records,sources={s['source_id']:s for s in o['sources']},targets=targets,
            memories=memories,scores=scores,text_config=dict(dimension=4,encoder_revision='qwen-fixed',
            tokenizer_revision='tokenizer-fixed',representation='tokens'),text_root=root,
            memory_config=dict(revision='memory-fixed',reference_id='base-fixed'),
            numeric=dict(model_revision='chronos-fixed',adapter_revision='native',postprocess_revision='identity'),
            identity={'fixture_sha256':'a'*64},missing_sources=set(),token_budget=16)

    def test_inference_keeps_masks_and_original_memory_and_has_no_target_dependency(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c=self.components(root);before=deepcopy(c['memories'])
            data=self.p.DevelopmentData(**c);e=data.evidence('a:1')
            self.assertEqual(e.memory_mask.tolist(),[[True,False,True]])
            self.assertEqual(e.score_status.tolist(),[[0,0,0]])
            self.assertFalse(hasattr(e,'targets'));self.assertFalse(hasattr(e,'future_target'))
            c['targets']['a:1']['values'][0][0]=999
            other=self.p.DevelopmentData(**c).evidence('a:1')
            torch.testing.assert_close(e.context,other.context)
            torch.testing.assert_close(e.text,other.text)
            self.assertEqual(c['memories'],before)
            with self.assertRaises(PermissionError):data.ids('FINAL_TEST')

    def test_two_updates_real_model_and_independent_saved_prediction_recalculation(self):
        from tests.test_chronos2_patch_text_fusion import backbone
        from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
        from timeline_v2.fixed_evidence.evaluation import evaluate_predictions
        import json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=self.p.DevelopmentData(**self.components(root))
            base=Chronos2PatchTextFusion(backbone().eval(),text_dim=4,width=8,heads=2)
            base.fixed_evidence_identity=dict(data.numeric)
            config=dict(seed=17,epochs=1,batch_size=1,lr=1e-4,weight_decay=.01,width=8,heads=2,
                        u_dim=4,device='cpu',token_budget=16)
            result=self.p.run_once(data,base,config,root/'run')
            self.assertEqual(result['status'],'completed')
            self.assertEqual(result['updates'],2)
            self.assertEqual(result['train_records_seen'],2)
            self.assertTrue(result['trainable_weights_changed'])
            self.assertTrue(result['frozen_weights_unchanged'])
            self.assertFalse(result['final_test_read'])
            self.assertFalse(result['semantic_accuracy_certified'])
            self.assertEqual(result['checkpoint_selection'],'last_only_no_tune_selection')
            for arm in ('native','full'):
                folder=root/'run'/arm
                p=json.loads((folder/'PROTOCOL.json').read_text())
                recomputed=evaluate_predictions(folder/'PREDICTIONS.jsonl',root/'run/TUNE_TARGETS.jsonl',p)
                self.assertEqual(recomputed,json.loads((folder/'METRICS.json').read_text()))
            with self.assertRaises(FileExistsError):self.p.run_once(data,base,config,root/'run')

    def test_reused_frozen_hidden_restores_exact_native_geometry_and_refuses_drift(self):
        from tests.test_chronos2_patch_text_fusion import backbone
        from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
        from timeline_v2.fixed_evidence.cache import encode_numeric
        from timeline_v2.fixed_evidence.model import decode_native_quantiles
        from timeline_v2.fixed_evidence.native_time import native_target_positions,select_native_points
        from timeline_v2.fixed_evidence.readout import ordered_quantiles
        self.assertTrue(hasattr(self.p,'FrozenNumericReuse'),'audited numeric reuse is missing')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=self.p.DevelopmentData(**self.components(root));e=data.evidence('a:1')
            base=Chronos2PatchTextFusion(backbone().eval(),text_dim=4,width=8,heads=2)
            base.fixed_evidence_identity=dict(data.numeric);c=encode_numeric(base,e)
            levels=base.backbone.chronos_config.quantiles
            q=ordered_quantiles(select_native_points(decode_native_quantiles(base.backbone,c.hidden,c),native_target_positions(e)),levels)
            feature=dict(hidden=c.hidden[0,0].numpy(),scale=np.asarray(float(c.scale.flatten()[0])),
                base_q=q.detach().numpy()[0,0],native_positions=native_target_positions(e)[0].numpy())
            reuse=self.p.FrozenNumericReuse(base);actual=reuse(e,feature)
            torch.testing.assert_close(actual.hidden,c.hidden,rtol=0,atol=0)
            torch.testing.assert_close(actual.loc,c.loc,rtol=0,atol=0)
            torch.testing.assert_close(actual.scale,c.scale,rtol=0,atol=0)
            self.assertEqual(actual.identity,c.identity)
            feature['native_positions']=feature['native_positions']+1
            with self.assertRaises(ValueError):reuse(e,feature)
            feature['native_positions']=feature['native_positions']-1
            feature['base_q']=feature['base_q']+1
            with self.assertRaises(ValueError):reuse(e,feature)

    def test_component_audit_must_bind_current_manifest_and_payload(self):
        import json
        from tests.test_fixed_evidence_data import file_hash
        self.assertTrue(hasattr(self.p,'verify_memory_component'),'audited component resolver is missing')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'MEMORY.jsonl').write_text('{}\n')
            manifest={'files':{'MEMORY.jsonl':file_hash(root/'MEMORY.jsonl')},'export_code_pins':{}}
            (root/'MEMORY_MANIFEST.json').write_text(json.dumps(manifest))
            audit=dict(status='MEMORY_COMPONENT_AUDITED_FOR_DEVELOPMENT_UNDER_PROXY_CLOCKS',
                       manifest_sha256=file_hash(root/'MEMORY_MANIFEST.json'),final_test_read=False)
            (root/'AUDIT.json').write_text(json.dumps(audit))
            self.p.verify_memory_component(root)
            (root/'MEMORY.jsonl').write_text('drift')
            with self.assertRaises(ValueError):self.p.verify_memory_component(root)
            (root/'MEMORY.jsonl').write_text('{}\n');audit['manifest_sha256']='0'*64
            (root/'AUDIT.json').write_text(json.dumps(audit))
            with self.assertRaises(ValueError):self.p.verify_memory_component(root)
