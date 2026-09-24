"""Already-exposed TUNE input delivery; no new split or target consumption."""
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def fixture():
    record=dict(record_id='NHC:AL012019:1:tune',family='NHC',entity_id='AL012019',group_id='AL012019',
        task_key='NHC',split='TUNE',origin='2019-06-01T00:00:00Z',
        target_times=['2019-06-01T03:00:00Z','2019-06-01T06:00:00Z'],target_available_at='2019-06-01T06:00:00Z',
        history=[dict(time='2019-05-31T18:00:00Z',available_at='2019-06-01T00:00:00Z',value=25.),
                 dict(time='2019-06-01T00:00:00Z',available_at='2019-06-01T00:00:00Z',value=30.)],
        text_refs=[dict(source_id='source1',issued_at='2019-05-31T21:00:00Z',available_at='2019-05-31T21:00:00Z')],
        source_kind='dataset_publication_proxy',exposure='previous_development',limitations=[])
    template=dict(domain='NHC tropical cyclone / already-exposed validation inputs',target='Wind in knots',
        history_length=64,history_sampling=dict(kind='fixed',step_hours=3),variable_ids=['vmax_kt'])
    docs={'source1':dict(source_id='source1',text='Original <NUM> narrative.\u2028Keep the full body.')}
    return record,template,docs


class TuneInputTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.prepare_fixed_evidence_tune_inputs'),
                             'TUNE input adapter missing')
        self.p=importlib.import_module('scripts.prepare_fixed_evidence_tune_inputs')

    def test_tune_request_preserves_full_sources_history_and_native_missing_slots(self):
        r,t,docs=fixture();before=deepcopy((r,t,docs))
        result=self.p.convert_tune(r,docs,t)
        self.assertEqual((r,t,docs),before)
        self.assertEqual(result['split'],'TUNE');self.assertEqual(result['request']['split'],'development')
        self.assertEqual(result['request']['record_id'],r['record_id'])
        self.assertEqual(result['request']['texts'][0]['text'],docs['source1']['text'])
        self.assertEqual(result['request']['history'],r['history'])
        self.assertEqual(result['request']['forecast_offsets_hours'],[3.,6.])
        self.assertEqual(result['context'][0][-4:],[None,25.,None,30.])
        self.assertEqual(len(result['history_times']),64)

    def test_final_candidate_refused_without_source_resolution(self):
        r,t,_=fixture();r['split']='FINAL_TEST_CANDIDATE'
        with self.assertRaisesRegex(PermissionError,'TUNE'):self.p.convert_tune(r,{},t)

    def test_missing_source_future_source_and_off_grid_history_fail_closed(self):
        r,t,docs=fixture()
        with self.assertRaisesRegex(ValueError,'source'):self.p.convert_tune(r,{},t)
        r['text_refs'][0]['available_at']='2019-06-01T03:00:00Z'
        with self.assertRaises(ValueError):self.p.convert_tune(r,docs,t)
        r,t,docs=fixture();r['history'][0]['time']='2019-05-31T19:00:00Z'
        with self.assertRaisesRegex(ValueError,'grid'):self.p.convert_tune(r,docs,t)

    def test_calendar_inputs_keep_real_month_starts_and_native_leads(self):
        r,t,docs=fixture();r.update(record_id='TimeMMD:Economy:tune',family='TimeMMD',entity_id='Economy',
            group_id='Economy',task_key='Economy',origin='2020-03-01T00:00:00Z',
            target_times=['2020-04-01T00:00:00Z','2020-05-01T00:00:00Z'],target_available_at='2020-05-01T00:00:00Z',text_refs=[])
        r['history']=[dict(time='2020-01-01T00:00:00Z',available_at='2020-02-01T00:00:00Z',value=1.),
                      dict(time='2020-02-01T00:00:00Z',available_at='2020-03-01T00:00:00Z',value=2.)]
        t.update(history_length=2,history_sampling=dict(kind='calendar',step_months=1,anchor='month_start'))
        result=self.p.convert_tune(r,{},t)
        self.assertEqual(result['history_times'],['2020-01-01T00:00:00Z','2020-02-01T00:00:00Z'])
        self.assertEqual(result['request']['forecast_offsets_hours'],[744.,1464.])

    def test_export_exact_membership_and_no_training_permission_or_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'out';r,t,docs=fixture()
            result=self.p.publish_tune([r],docs,{('NHC','NHC'):t},[],[],{},out,expected_counts={'NHC':1})
            self.assertEqual(result['records'],1);self.assertFalse(result['training_allowed'])
            saved=list(self.p.rows(out/'RECORDS.jsonl'))
            self.assertEqual([x['record_id'] for x in saved],[r['record_id']])
            self.assertEqual(saved[0]['request']['texts'][0]['text'],docs['source1']['text'])
            self.assertFalse((out/'BUNDLE_MANIFEST.json').exists())
            with self.assertRaises(FileExistsError):
                self.p.publish_tune([r],docs,{('NHC','NHC'):t},[],[],{},out,expected_counts={'NHC':1})

    def test_train_group_overlap_and_conflicting_source_identity_refused(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'out';r,t,docs=fixture();fit=deepcopy(r);fit['record_id']='other';fit['split']='FIT'
            with self.assertRaisesRegex(ValueError,'overlap'):
                self.p.publish_tune([r],docs,{('NHC','NHC'):t},[fit],[],{},out,expected_counts={'NHC':1})
            second=deepcopy(r);second['record_id']='NHC:AL022019:1:tune';second['entity_id']=second['group_id']='AL022019'
            second['text_refs'][0]['issued_at']='2019-05-31T18:00:00Z'
            with self.assertRaisesRegex(ValueError,'source.*conflict'):
                self.p.publish_tune([r,second],docs,{('NHC','NHC'):t},[],[],{},out,expected_counts={'NHC':2})


if __name__=='__main__':unittest.main()
