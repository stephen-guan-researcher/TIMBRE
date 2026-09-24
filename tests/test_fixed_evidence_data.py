"""Synthetic contract fixtures; no real FIT/TUNE/TEST outcomes are accessed."""
import copy
from datetime import datetime,timedelta,timezone
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,
                                    separators=(',',':')).encode()).hexdigest()


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def iso(time):return time.isoformat().replace('+00:00','Z')


def fixture_objects(root):
    records=[];sources=[];scores=[];memories=[];targets={k:[] for k in ('FIT','TUNE','FINAL_TEST')}
    for entity in ('a','b'):
        for month,split in enumerate(targets,1):
            origin=datetime(2020,month,1,tzinfo=timezone.utc);rid=f'{entity}:{month}'
            grid=[iso(origin-timedelta(hours=h)) for h in (12,9,6,3)]
            sid='source:'+rid;issued=iso(origin-timedelta(hours=4));text='An ongoing demand mechanism is conditional, not an observed future outcome.'
            request=dict(record_id=rid,domain='controlled load',target='load in MW',origin=iso(origin),
                split={'FIT':'train_fit','TUNE':'train_select','FINAL_TEST':'test'}[split],source_kind='empirical_asof',
                history=[dict(time=grid[i],available_at=grid[i],value=v) for i,v in [(0,100),(1,101),(3,103)]],
                texts=[dict(source_id=sid,issued_at=issued,available_at=issued,text=text)],forecast_offsets_hours=[0,24,120])
            ih=canonical_hash(request);tt=[iso(origin+timedelta(hours=h)) for h in (0,24,120)]
            records.append(dict(record_id=rid,input_sha256=ih,family='fixture',entity_id=entity,group_id=entity,
                split=split,request=request,variable_ids=['load'],history_times=grid,
                history_sampling=dict(kind='fixed',step_hours=3),context=[[100,101,None,103]],
                context_mask=[[True,True,False,True]],context_available_at=[[grid[0],grid[1],None,grid[3]]],
                target_times=tt))
            fp='features/'+rid.replace(':','_')+'.npy';(root/'features').mkdir(exist_ok=True)
            np.save(root/fp,np.array([[1,2,3,4],[np.nan]*4],dtype=np.float32),allow_pickle=False)
            sources.append(dict(source_id=sid,text=text,text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                issued_at=issued,available_at=issued,availability_kind='empirical_asof',source_set=[sid],
                encoding=dict(path=fp,sha256=file_hash(root/fp),shape=[2,4],dtype='float32',
                    encoder_revision='qwen-fixed',tokenizer_revision='tokenizer-fixed',representation='tokens'),
                token_mask=[True,False]))
            scores.append(dict(record_id=rid,input_sha256=ih,score_protocol='estimate-v1',model_revision='teacher-fixed',
                reference_id='no-numeric-reference',binding_status='accepted',source_set=[sid],
                hours=[0,24,120],values=[[None,None,None,None],[0,.5,-.1,.1],[.2,.4,-.1,.4]],
                status=['unknown','neutral','inferred'],reference=[None,None,None],reference_mask=[False]*3))
            memories.append(dict(record_id=rid,input_sha256=ih,memory_revision='memory-fixed',query_id=rid,
                query_sha256='1'*64,reference_id='base-fixed',response_units='native residual',binding_status='accepted',
                source_set=None,hours=[0,24,120],values=[.1,None,.2],mask=[True,False,True],
                dispersion=[.2,None,.4],effective_count=[1,None,1],weights=[[1.],[0.],[1.]],
                donors=[dict(record_id='past:'+entity,origin='2018-01-01T00:00:00Z',
                    source_available_at='2018-01-01T00:00:00Z',outcome_available_at='2018-01-07T00:00:00Z')]))
            targets[split].append(dict(record_id=rid,target_times=list(tt),values=[[104,105,None]],mask=[[True,True,False]]))
    splits=dict(members={s:[r['record_id'] for r in records if r['split']==s] for s in targets},
        group_disjoint_families=['NHC','CAF'],exposure_ledger=[],final_test_targets_sealed=True)
    return dict(records=records,sources=sources,scores=scores,memories=memories,targets=targets,splits=splits)


def publish_fixture(root,objects,*,semantic=True):
    names={'RECORDS.jsonl':'records','SOURCE_VIEWS.jsonl':'sources','SCORE_BINDINGS.jsonl':'scores','MEMORY_BINDINGS.jsonl':'memories'}
    for name,key in names.items():
        (root/name).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in objects[key]))
    (root/'SPLITS.json').write_text(json.dumps(objects['splits']))
    bound={n:file_hash(root/n) for n in [*names,'SPLITS.json']}
    (root/'VALIDATION.json').write_text(json.dumps(dict(status='accepted',semantic_acceptance=semantic,bound_files=bound)))
    target_files={}
    for split,rows in objects['targets'].items():
        name=f'{split}_TARGETS.jsonl';(root/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        target_files[split]=dict(path=name,sha256=file_hash(root/name))
    manifest=dict(schema='fixed-evidence-bundle-v1',status='accepted',files={**bound,'VALIDATION.json':file_hash(root/'VALIDATION.json')},
        family_counts={'fixture':6},target_files=target_files,
        text=dict(encoder_revision='qwen-fixed',tokenizer_revision='tokenizer-fixed',dimension=4,representation='tokens'),
        score=dict(protocol='estimate-v1',model_revision='teacher-fixed',reference_id='no-numeric-reference',fields=['score','confidence','lower','upper']),
        memory=dict(revision='memory-fixed',reference_id='base-fixed'),
        numeric=dict(model_revision='chronos-fixed',adapter_revision='native',postprocess_revision='identity'))
    (root/'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest));return manifest


class FixedEvidenceDataTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'timeline_v2/fixed_evidence/data.py').is_file(),'fixed-evidence data implementation missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.data')

    def load(self,root,objects=None,allowed=('FIT','TUNE')):
        if objects is not None:publish_fixture(root,objects)
        return self.p.load_bundle(root,allowed_splits=allowed)

    def test_unknown_neutral_and_missing_reference_remain_distinct(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);b=self.load(root,o)
            e,y=self.p.build_batch(b,['a:1','b:1'])
            self.assertEqual(e.context.shape,(2,1,4))
            self.assertEqual(e.score_status.tolist(),[[1,2,3],[1,2,3]])
            self.assertFalse(e.reference_mask.any())
            self.assertEqual(e.score_values[0,:,0].tolist(),[0,0,torch.tensor(.2).item()])
            self.assertEqual(e.memory_mask[0].tolist(),[True,False,True])
            self.assertEqual(y.mask[0].tolist(),[[True,True,False]])
            self.assertFalse(hasattr(e,'future_target'));self.assertFalse(hasattr(e,'targets'))
            self.assertEqual(e.memory_receipts[0]['weights'],((1.,),(0.,),(1.,)))

    def test_changed_input_and_fixed_score_identity_cannot_reuse_score(self):
        for key,value in [('input_sha256','0'*64),('model_revision','other'),('reference_id','other'),('score_protocol','other')]:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as d:
                root=Path(d);o=fixture_objects(root);o['scores'][0][key]=value;publish_fixture(root,o)
                with self.assertRaisesRegex(ValueError,key):self.load(root)

    def test_unrecorded_history_edit_and_future_extra_fields_are_rejected(self):
        for change in ('history','extra','request_extra'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as d:
                root=Path(d);o=fixture_objects(root);r=o['records'][0]
                if change=='history':r['context'][0][0]=999
                elif change=='extra':r['future_target']=[999]
                else:r['request']['y']=[999]
                publish_fixture(root,o)
                with self.assertRaises(ValueError):self.load(root)

    def test_future_donors_self_donors_and_future_sources_are_rejected(self):
        for change in ('outcome','self','source'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as d:
                root=Path(d);o=fixture_objects(root)
                if change=='outcome':o['memories'][0]['donors'][0]['outcome_available_at']='2021-01-01T00:00:00Z'
                elif change=='self':o['memories'][0]['donors'][0]['record_id']='a:1'
                else:o['sources'][0]['available_at']='2021-01-01T00:00:00Z'
                publish_fixture(root,o)
                with self.assertRaisesRegex(ValueError,'a:1|source:a:1'):self.load(root)

    def test_regular_grid_gap_keeps_slot_and_mask(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);b=self.load(root,o);e=self.p.build_evidence(b,['a:1'])
            self.assertEqual(e.context_mask.tolist(),[[[True,True,False,True]]])
            self.assertEqual((e.history_times[0]-e.origins[0]).tolist(),[-43200,-32400,-21600,-10800])
            r=o['records'][0]
            for k in ('context','context_mask','context_available_at'):r[k][0].pop(2)
            r['history_times'].pop(2);publish_fixture(root,o)
            with self.assertRaisesRegex(ValueError,'regular|grid'):self.load(root)

    def test_month_end_leads_come_from_actual_timestamps(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);r=o['records'][0]
            # February 29 to April 30 is 61 days, not a fixed 60-day horizon.
            r['target_times']=['2020-02-29T00:00:00Z','2020-03-31T00:00:00Z','2020-04-30T00:00:00Z']
            r['request']['forecast_offsets_hours']=[1416,2160,2880];r['input_sha256']=canonical_hash(r['request'])
            for key in ('scores','memories'):o[key][0]['input_sha256']=r['input_sha256']
            o['scores'][0]['hours']=[1416,2160,2880]
            # Keep only this record to isolate the calendar contract from split overlap.
            for key in ('records','scores','memories'):o[key]=o[key][:1]
            o['splits']['members']={'FIT':['a:1'],'TUNE':[],'FINAL_TEST':[]}
            m=publish_fixture(root,o);m['family_counts']={'fixture':1};(root/'BUNDLE_MANIFEST.json').write_text(json.dumps(m))
            b=self.load(root);e=self.p.build_evidence(b,['a:1'])
            self.assertEqual(e.lead_hours.tolist(),[[1416,2160,2880]])
            self.assertEqual(e.lead_hours[0,2].item()-e.lead_hours[0,0].item(),1464)
            self.assertEqual(e.lead_hours[0,1].item()-e.lead_hours[0,0].item(),744)

    def test_inference_never_opens_target_files_and_final_targets_are_sealed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);publish_fixture(root,o)
            original=Path.open;opened=[]
            def guard(path,*args,**kwargs):
                if 'TARGETS' in path.name:raise AssertionError('inference opened future targets')
                opened.append(path.name);return original(path,*args,**kwargs)
            with patch.object(Path,'open',guard):
                b=self.load(root,allowed=('FINAL_TEST',));e=self.p.build_evidence(b,['a:3'])
                self.assertEqual(e.record_ids,('a:3',))
                with self.assertRaises(PermissionError):self.p.build_batch(b,['a:3'])
            with self.assertRaises(PermissionError):self.p.build_evidence(self.load(root),['a:3'])

    def test_target_store_reuses_verified_snapshot_without_reopening_labels(self):
        self.assertTrue(hasattr(self.p,'TargetStore'),'reusable development target store missing')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);b=self.load(root,fixture_objects(root));store=self.p.TargetStore(b)
            first=store.get(['a:1']);first.values.fill_(999)
            # Mutating a returned tensor or an on-disk file cannot mutate the
            # frozen in-run snapshot. Drift is caught at the explicit boundary.
            (root/'FIT_TARGETS.jsonl').write_text('{}\n')
            other=store.get(['b:1','a:1'])
            self.assertEqual(other.record_ids,('b:1','a:1'))
            self.assertEqual(other.values.tolist(),[[[104,105,0]],[[104,105,0]]])
            self.assertEqual(other.mask.tolist(),[[[True,True,False]],[[True,True,False]]])
            with self.assertRaisesRegex(ValueError,'hash'):store.verify()

    def test_target_store_refuses_final_before_open_and_does_not_read_other_splits(self):
        self.assertTrue(hasattr(self.p,'TargetStore'),'reusable development target store missing')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);b=self.load(root,fixture_objects(root),allowed=('FIT','TUNE','FINAL_TEST'))
            (root/'TUNE_TARGETS.jsonl').unlink();(root/'FINAL_TEST_TARGETS.jsonl').unlink()
            with self.assertRaisesRegex(PermissionError,'FINAL_TEST'):
                self.p.TargetStore(b,splits=('FIT','FINAL_TEST'))
            store=self.p.TargetStore(b,splits=('FIT',))
            with self.assertRaises(PermissionError):store.get(['a:3'])
            with self.assertRaises(PermissionError):store.get(['a:2'])
            self.assertEqual(store.get(['a:1']).values.tolist(),[[[104,105,0]]])
            store.verify()

    def test_target_store_initial_hash_and_selected_time_axes_are_checked(self):
        self.assertTrue(hasattr(self.p,'TargetStore'),'reusable development target store missing')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);b=self.load(root,o)
            (root/'FIT_TARGETS.jsonl').write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'hash'):self.p.TargetStore(b).get(['a:1'])
            o['targets']['FIT'][0]['target_times'][0]='2020-01-01T01:00:00Z'
            b=self.load(root,o)
            with self.assertRaisesRegex(ValueError,'target_times'):self.p.TargetStore(b).get(['a:1'])

    def test_target_store_exports_original_precision_separate_from_float32_training(self):
        self.assertTrue(hasattr(self.p.TargetStore,'rows'),'exact-precision label export missing')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);o['targets']['FIT'][0]['values'][0][0]=104.123456789
            store=self.p.TargetStore(self.load(root,o));rows=store.rows(['a:1'])
            self.assertEqual(rows[0]['values'][0][0],104.123456789)
            rows[0]['values'][0][0]=999
            self.assertEqual(store.rows(['a:1'])[0]['values'][0][0],104.123456789)

    def test_hash_drift_pending_semantics_and_source_encoding_drift_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);publish_fixture(root,o,semantic=False)
            with self.assertRaisesRegex(ValueError,'semantic'):self.load(root)
            publish_fixture(root,o);(root/'RECORDS.jsonl').write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'hash'):self.load(root)
            publish_fixture(root,o);b=self.load(root)
            np.save(root/o['sources'][0]['encoding']['path'],np.zeros((2,4),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,'hash'):self.p.build_evidence(b,['a:1'])

    def test_masks_hide_nonfinite_padding_but_visible_nonfinite_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);b=self.load(root,o)
            e=self.p.build_evidence(b,['a:1']);self.assertTrue(torch.isfinite(e.text).all())
            o['sources'][0]['token_mask']=[True,True];publish_fixture(root,o)
            with self.assertRaisesRegex(ValueError,'nonfinite'):self.p.build_evidence(self.load(root),['a:1'])

    def test_multivariate_group_and_readonly_bindings_are_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);r=o['records'][0];r['variable_ids'].append('auxiliary')
            r['context'].append([200,201,None,203]);r['context_mask'].append([True,True,False,True])
            r['context_available_at'].append(copy.deepcopy(r['context_available_at'][0]))
            b=self.load(root,o);e=self.p.build_evidence(b,['a:1'])
            self.assertEqual(e.context.shape,(1,2,4));self.assertEqual(e.group_ids.tolist(),[[0,0]])
            with self.assertRaises(TypeError):b.records['a:1']['context'][0][0]=999
            self.assertEqual(e.variable_ids,(('load','auxiliary'),))

    def test_split_overlap_and_bad_target_binding_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);o['splits']['members']['TUNE'].append('a:1');publish_fixture(root,o)
            with self.assertRaisesRegex(ValueError,'split'):self.load(root)
            o=fixture_objects(root);o['targets']['FIT'][0]['target_times'][0]='2030-01-01T00:00:00Z';publish_fixture(root,o)
            b=self.load(root)
            with self.assertRaisesRegex(ValueError,'target_times'):self.p.build_batch(b,['a:1'])

    def test_native_unknown_zero_confidence_is_preserved_without_fabricating_a_score(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root)
            o['scores'][0]['values'][0]=[None,0,None,None]
            b=self.load(root,o);e=self.p.build_evidence(b,['a:1'])
            self.assertEqual(e.score_receipts[0]['values'][0],(None,0,None,None))
            self.assertEqual(e.score_status[0,0].item(),1)
            for bad in ([.1,0,None,None],[None,.1,None,None]):
                o['scores'][0]['values'][0]=bad;publish_fixture(root,o)
                with self.assertRaisesRegex(ValueError,'unknown'):self.load(root)

    def test_supported_score_must_have_positive_confidence_and_correct_status(self):
        for status,value,confidence in [('inferred',0,.4),('neutral',0,0)]:
            with self.subTest(status=status),tempfile.TemporaryDirectory() as d:
                root=Path(d);o=fixture_objects(root)
                o['scores'][0]['status'][1]=status;o['scores'][0]['values'][1]=[value,confidence,-.1,.1]
                publish_fixture(root,o)
                with self.assertRaisesRegex(ValueError,'score|confidence'):self.load(root)

    def test_float32_overflow_is_rejected_before_model_input(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);r=o['records'][0]
            r['context'][0][0]=1e100;r['request']['history'][0]['value']=1e100
            r['input_sha256']=canonical_hash(r['request'])
            for key in ('scores','memories'):o[key][0]['input_sha256']=r['input_sha256']
            publish_fixture(root,o)
            with self.assertRaisesRegex(ValueError,'finite|float32'):self.p.build_evidence(self.load(root),['a:1'])

    def test_complete_group_batch_rejects_mixed_variable_counts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);r=o['records'][0]
            r['variable_ids'].append('aux');r['context'].append([1,2,None,3])
            r['context_mask'].append([True,True,False,True]);r['context_available_at'].append(r['context_available_at'][0][:])
            b=self.load(root,o)
            with self.assertRaisesRegex(ValueError,'complete groups'):self.p.build_evidence(b,['a:1','b:1'])

    def test_calendar_history_grid_accepts_month_ends_without_compressing_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);r=o['records'][0]
            grid=['2019-08-31T00:00:00Z','2019-09-30T00:00:00Z','2019-10-31T00:00:00Z','2019-11-30T00:00:00Z']
            r['history_times']=grid;r['history_sampling']=dict(kind='calendar',step_months=1,anchor='month_end')
            r['context_available_at']=[[grid[0],grid[1],None,grid[3]]]
            for item,index in zip(r['request']['history'],(0,1,3)):item['time']=grid[index];item['available_at']=grid[index]
            r['input_sha256']=canonical_hash(r['request'])
            for key in ('scores','memories'):o[key][0]['input_sha256']=r['input_sha256']
            b=self.load(root,o);e=self.p.build_evidence(b,['a:1'])
            self.assertEqual(e.history_mask.tolist(),[[True]*4]);self.assertFalse(e.context_mask[0,0,2])
            r['history_times'][2]='2019-11-30T00:00:00Z';publish_fixture(root,o)
            with self.assertRaisesRegex(ValueError,'grid'):self.load(root)

    def test_path_escape_and_integer_masks_are_rejected(self):
        for change in ('path','symlink','mask'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as d,tempfile.TemporaryDirectory() as other:
                root=Path(d);o=fixture_objects(root)
                if change=='mask':o['records'][0]['context_mask'][0][0]=1
                elif change=='path':o['sources'][0]['encoding']['path']='../outside.npy'
                else:
                    (root/'escaped.npy').symlink_to(Path(other)/'outside.npy')
                    o['sources'][0]['encoding']['path']='escaped.npy'
                publish_fixture(root,o)
                with self.assertRaises(ValueError):self.load(root)

    def test_nhc_event_split_and_earlier_labels_cannot_cross_development_split(self):
        for change in ('storm','time'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as d:
                root=Path(d);o=fixture_objects(root)
                if change=='storm':
                    for r in o['records']:r['family']='NHC'
                    m=publish_fixture(root,o);m['family_counts']={'NHC':6}
                    (root/'BUNDLE_MANIFEST.json').write_text(json.dumps(m))
                else:
                    r=o['records'][0];r['target_times'][2]='2020-02-02T00:00:00Z'
                    r['request']['forecast_offsets_hours'][2]=768;r['input_sha256']=canonical_hash(r['request'])
                    for key in ('scores','memories'):o[key][0]['input_sha256']=r['input_sha256']
                    o['scores'][0]['hours'][2]=768;publish_fixture(root,o)
                with self.assertRaisesRegex(ValueError,'split'):self.load(root)

    def test_validation_receipt_and_target_hash_remain_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root);b=self.load(root,o)
            receipt=self.p.validate_bundle(b)
            self.assertEqual(receipt['bundle_manifest_sha256'],file_hash(root/'BUNDLE_MANIFEST.json'))
            self.assertFalse(receipt['targets_read']);self.assertFalse(receipt['semantics_independently_rechecked'])
            (root/'FIT_TARGETS.jsonl').write_text('{}\n')
            self.p.build_evidence(b,['a:1'])
            with self.assertRaisesRegex(ValueError,'hash'):self.p.build_batch(b,['a:1'])

    def test_native_per_horizon_memory_weights_stay_exact_and_readonly(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root)
            o['memories'][0]['weights']=[[1.],[0.],[1.]]
            b=self.load(root,o);e=self.p.build_evidence(b,['a:1'])
            self.assertEqual(e.memory_receipts[0]['weights'],((1.,),(0.,),(1.,)))
            with self.assertRaises(TypeError):e.memory_receipts[0]['weights'][0][0]=.5

    def test_memory_cannot_claim_an_outcome_before_its_case_origin(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root)
            o['memories'][0]['donors'][0]['outcome_available_at']='2017-01-01T00:00:00Z'
            publish_fixture(root,o)
            with self.assertRaisesRegex(ValueError,'outcome'):self.load(root)

    def test_exposed_final_records_cannot_be_relabelled_as_unseen(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root)
            o['splits']['exposure_ledger']=[dict(record_ids=['a:3'],purpose='earlier validation')]
            publish_fixture(root,o)
            with self.assertRaisesRegex(ValueError,'exposure|exposed'):self.load(root)

    def test_original_memory_reference_has_its_own_missingness(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);o=fixture_objects(root)
            o['memories'][0].update(reference=[100,None,110],reference_mask=[True,False,True])
            b=self.load(root,o);e=self.p.build_evidence(b,['a:1'])
            self.assertEqual(e.memory_reference.tolist(),[[100,0,110]])
            self.assertEqual(e.memory_reference_mask.tolist(),[[True,False,True]])
            old=self.p.build_evidence(b,['b:1']);self.assertFalse(old.memory_reference_mask.any())


if __name__=='__main__':unittest.main()
