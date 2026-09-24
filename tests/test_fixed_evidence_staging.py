"""Lossless real-input staging; no scoring or future label files required."""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from tests.test_fixed_evidence_data import fixture_objects,file_hash,canonical_hash


def staging_fixture(root):
    objects=fixture_objects(root);records=[r for r in objects['records'] if r['split']=='FIT']
    requests=root/'requests.jsonl';requests.write_text(''.join(json.dumps(r['request'])+'\n' for r in records))
    horizons={r['record_id']:dict(record_id=r['record_id'],family='fixture',native_target_timestamps=r['target_times']) for r in records}
    members={r['record_id']:dict(record_id=r['record_id'],family='fixture',entity_id=r['entity_id'],group_id=r['group_id'],
        split='FIT',origin=r['request']['origin'],target_times=r['target_times'],target_available_at=r['target_times'][-1],
        text_refs=[{k:s[k] for k in ('source_id','issued_at','available_at')} for s in r['request']['texts']]) for r in records}
    geometry={r['record_id']:dict(history_times=r['history_times'],history_sampling=r['history_sampling'],variable_ids=r['variable_ids']) for r in records}
    return dict(request_paths={'fixture':requests},horizons=horizons,memberships=members,geometry=geometry,
        expected_counts={'fixture':2},source_hashes={str(requests.resolve()):file_hash(requests)}),records


class TrainingStagingTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.prepare_fixed_evidence_training'),'real-input staging adapter missing')
        self.p=importlib.import_module('scripts.prepare_fixed_evidence_training')

    def test_three_hour_history_restores_missing_slots_without_changing_request(self):
        origin=datetime(2020,1,1,tzinfo=timezone.utc)
        def iso(t):return t.isoformat().replace('+00:00','Z')
        request=dict(record_id='NHC:storm:1',domain='NHC',target='wind in kt',split='train_fit',
            source_kind='dataset_publication_proxy',origin=iso(origin),texts=[],forecast_offsets_hours=[3,6],
            history=[dict(time=iso(origin-timedelta(hours=6)),available_at=iso(origin),value=25.),
                     dict(time=iso(origin),available_at=iso(origin),value=30.)])
        original=deepcopy(request)
        membership=dict(record_id=request['record_id'],family='NHC',entity_id='storm',group_id='storm',split='FIT',origin=request['origin'])
        horizon=dict(record_id=request['record_id'],family='NHC',native_target_timestamps=[iso(origin+timedelta(hours=h)) for h in (3,6)])
        times=[iso(origin-timedelta(hours=3*i)) for i in range(63,-1,-1)]
        result=self.p.convert_record(request,horizon,membership,
            dict(history_times=times,history_sampling={'kind':'fixed','step_hours':3},variable_ids=['vmax_kt']))
        self.assertEqual(result['request'],original);self.assertEqual(request,original)
        self.assertEqual(result['input_sha256'],canonical_hash(original))
        self.assertEqual(len(result['context'][0]),64)
        self.assertEqual(result['context'][0][-4:],[None,25.,None,30.])
        self.assertEqual(result['context_mask'][0][-4:],[False,True,False,True])
        self.assertEqual(sum(result['context_mask'][0]),2)
        self.assertIsNone(result['context_available_at'][0][-2])

    def test_calendar_grid_uses_real_month_ends_and_keeps_leap_day(self):
        times=self.p.history_grid('2020-03-31T12:00:00Z',4,{'kind':'calendar','step_months':1,'anchor':'month_end'})
        self.assertEqual(times,['2019-12-31T12:00:00Z','2020-01-31T12:00:00Z','2020-02-29T12:00:00Z','2020-03-31T12:00:00Z'])

    def test_caf_logical_clock_matches_original_constructor_and_native_tail(self):
        self.assertTrue(hasattr(self.p,'caf_history_times'),'CAF original logical clock adapter missing')
        native={'past_timestamp':['2019-12-31 12:00:00','2020-01-31 12:00:00',
                                  '2020-02-29T20:00:00+08:00','2020-03-31 12:00:00']}
        self.assertEqual(self.p.caf_history_times(native,3),
            ['2020-01-31T12:00:00Z','2020-02-29T12:00:00Z','2020-03-31T12:00:00Z'])
        with self.assertRaisesRegex(ValueError,'short'):self.p.caf_history_times(native,5)
        # Only CAF source metadata has this declared logical-clock convention.
        with self.assertRaisesRegex(ValueError,'timezone'):
            self.p.history_grid('2020-03-31 12:00:00',3,{'kind':'fixed','step_hours':24})

    def test_wrong_grid_or_horizon_cannot_retime_observed_values(self):
        with tempfile.TemporaryDirectory() as d:
            inputs,records=staging_fixture(Path(d));r=records[0];rid=r['record_id']
            for field in ('grid','target'):
                geometry=deepcopy(inputs['geometry'][rid]);horizon=deepcopy(inputs['horizons'][rid])
                if field=='grid':geometry['history_times']=geometry['history_times'][1:]
                else:horizon['native_target_timestamps'][0]='2020-01-01T01:00:00Z'
                with self.assertRaises(ValueError):self.p.convert_record(r['request'],horizon,inputs['memberships'][rid],geometry)

    def test_staged_records_are_exact_and_never_a_training_permit(self):
        from timeline_v2.fixed_evidence.data import _record,load_bundle
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs,original=staging_fixture(root)
            result=self.p.stage_inputs(**inputs,output=root/'out')
            rows=[json.loads(line) for line in (root/'out/RECORDS.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),2)
            for row,expected in zip(rows,original):
                _record(row);self.assertEqual(row,expected)
            self.assertEqual(result['status'],'INPUTS_STAGED_NOT_TRAINING_READY')
            self.assertFalse(result['training_allowed']);self.assertFalse(result['semantic_acceptance'])
            self.assertEqual(result['families']['fixture']['masked_history_slots'],2)
            self.assertEqual(result['source_views'],2)
            self.assertEqual(result['future_target_values_read'],False)
            self.assertFalse((root/'out/BUNDLE_MANIFEST.json').exists())
            with self.assertRaises(FileNotFoundError):load_bundle(root/'out')
            with self.assertRaises(FileExistsError):self.p.stage_inputs(**inputs,output=root/'out')

    def test_missing_membership_and_changed_source_hash_cannot_publish_ready_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs,_=staging_fixture(root)
            broken=deepcopy(inputs);broken['source_hashes'][str((root/'requests.jsonl').resolve())]='0'*64
            with self.assertRaisesRegex(ValueError,'hash'):self.p.stage_inputs(**broken,output=root/'bad')
            self.assertFalse((root/'bad').exists())
            broken=deepcopy(inputs);broken['memberships'].pop('b:1')
            with self.assertRaisesRegex(ValueError,'membership'):self.p.stage_inputs(**broken,output=root/'missing')
            self.assertFalse((root/'missing/STAGING_MANIFEST.json').exists())

    def test_source_id_conflict_is_not_resolved_by_silently_choosing_one_body(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs,records=staging_fixture(root)
            changed=deepcopy(records[1]['request']);changed['texts'][0]['source_id']=records[0]['request']['texts'][0]['source_id']
            changed['texts'][0]['text']='Conflicting source body.'
            path=root/'requests.jsonl';path.write_text(json.dumps(records[0]['request'])+'\n'+json.dumps(changed)+'\n')
            inputs['source_hashes'][str(path.resolve())]=file_hash(path)
            inputs['memberships']['b:1']['text_refs'][0]['source_id']=changed['texts'][0]['source_id']
            with self.assertRaisesRegex(ValueError,'source.*conflict'):self.p.stage_inputs(**inputs,output=root/'bad')

    def test_no_final_test_request_or_overlapping_evaluation_can_be_staged_as_fit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);inputs,records=staging_fixture(root)
            with self.assertRaisesRegex(ValueError,'overlap'):
                self.p.stage_inputs(**inputs,output=root/'overlap',evaluation=[inputs['memberships']['a:1']])
            changed=deepcopy(records[0]['request']);changed['split']='test'
            with self.assertRaisesRegex(PermissionError,'FIT'):
                self.p.convert_record(changed,inputs['horizons']['a:1'],inputs['memberships']['a:1'],inputs['geometry']['a:1'])


if __name__=='__main__':unittest.main()
