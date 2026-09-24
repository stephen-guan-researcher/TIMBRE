"""Development labels: exact native clocks/units and no final-test access."""
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from tests.test_fixed_evidence_data import file_hash


def record(rid='series:1',split='FIT'):
    return dict(record_id=rid,family='fixture',split=split,origin='2020-01-01T00:00:00Z',
                target_times=['2020-02-01T00:00:00Z','2020-03-01T00:00:00Z'])


class TargetStagingTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.prepare_fixed_evidence_targets'),
                             'development target adapter missing')
        self.p=importlib.import_module('scripts.prepare_fixed_evidence_targets')

    def test_csv_native_calendar_period_ends_and_original_precision(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'series.csv'
            path.write_text('date,ID,value\n2020-01-01,load,123.123456789012\n2020-02-01,load,\n2020-03-01,load,FORBIDDEN_FINAL_VALUE\n')
            r=record();loc=dict(record_id=r['record_id'],path=str(path),format='csv_rows',rows=[0,1],
                column='value',time_column='date',frequency='M',selector={'ID':'load'})
            result=self.p.read_targets([r],{r['record_id']:loc},{str(path):file_hash(path)})
            self.assertEqual(result,[dict(record_id=r['record_id'],target_times=r['target_times'],
                values=[[123.123456789012,None]],mask=[[True,False]])])

    def test_csv_wrong_clock_or_entity_rejected_instead_of_relabelling(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'series.csv';path.write_text('date,ID,value\n2020-02-01,wrong,12\n2020-03-01,wrong,13\n')
            r=record();loc=dict(record_id=r['record_id'],path=str(path),format='csv_rows',rows=[0,1],
                column='value',time_column='date',frequency='instant',selector={'ID':'load'})
            with self.assertRaisesRegex(ValueError,'entity'):
                self.p.read_targets([r],{r['record_id']:loc},{str(path):file_hash(path)})
            loc['selector']={'ID':'wrong'};loc['frequency']='M'
            with self.assertRaisesRegex(ValueError,'clock'):
                self.p.read_targets([r],{r['record_id']:loc},{str(path):file_hash(path)})

    def test_npz_exact_identity_and_original_evaluation_mask(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fit.npz'
            np.savez(path,ids=np.array(['a','b']),y=np.array([[3.,np.nan],[25.,70.]]),
                     mask=np.array([[1,0],[1,0]],dtype=np.uint8))
            r=record('b');loc=dict(record_id='b',path=str(path),format='npz_row',row=1,member='y',
                mask_member='mask',id_member='ids',expected_id='b',timestamps=r['target_times'])
            result=self.p.read_targets([r],{'b':loc},{str(path):file_hash(path)})
            self.assertEqual(result[0]['values'],[[25.,None]])
            self.assertEqual(result[0]['mask'],[[True,False]])
            loc['row']=0
            with self.assertRaisesRegex(ValueError,'identity'):
                self.p.read_targets([r],{'b':loc},{str(path):file_hash(path)})

    def test_final_split_refused_before_any_source_file_access(self):
        for split in ('FINAL_TEST','FINAL_TEST_CANDIDATE'):
            r=record(split=split)
            with self.assertRaisesRegex(PermissionError,'FIT/TUNE'):
                self.p.read_targets([r],{r['record_id']:{'path':'/nonexistent/sealed.npz'}},
                                    {'/nonexistent/sealed.npz':'0'*64})

    def test_source_drift_missing_membership_and_unknown_transform_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fit.npz';np.savez(path,ids=['a'],y=[[3.,4.]],mask=[[True,True]])
            r=record('a');loc=dict(record_id='a',path=str(path),format='npz_row',row=0,member='y',
                mask_member='mask',id_member='ids',expected_id='a',timestamps=r['target_times'])
            with self.assertRaisesRegex(ValueError,'hash'):
                self.p.read_targets([r],{'a':loc},{str(path):'0'*64})
            with self.assertRaisesRegex(ValueError,'membership'):
                self.p.read_targets([r],{},{str(path):file_hash(path)})
            loc['value_transform']='standardize'
            with self.assertRaisesRegex(ValueError,'transform'):
                self.p.read_targets([r],{'a':loc},{str(path):file_hash(path)})

    def test_nonbinary_mask_or_valid_nonfinite_value_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fit.npz';r=record('a')
            loc=dict(record_id='a',path=str(path),format='npz_row',row=0,member='y',
                mask_member='mask',id_member='ids',expected_id='a',timestamps=r['target_times'])
            for values,masks in (([3.,4.],[1,2]),([3.,np.nan],[1,1])):
                np.savez(path,ids=['a'],y=[values],mask=[masks])
                with self.assertRaises(ValueError):self.p.read_targets([r],{'a':loc},{str(path):file_hash(path)})

    def test_publish_split_files_never_grants_training_permission(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'fit.npz';np.savez(path,ids=['a','b'],y=[[3.,4.],[5.,6.]],mask=[[True,True]]*2)
            records=[record('a'),record('b','TUNE')]
            locators={r['record_id']:dict(record_id=r['record_id'],path=str(path),format='npz_row',row=i,
                member='y',mask_member='mask',id_member='ids',expected_id=r['record_id'],timestamps=r['target_times']) for i,r in enumerate(records)}
            result=self.p.publish_targets(records,locators,{str(path):file_hash(path)},root/'out',
                                          expected_counts={'FIT:fixture':1,'TUNE:fixture':1})
            self.assertFalse(result['training_allowed']);self.assertFalse(result['final_test_values_deserialized'])
            self.assertEqual(result['counts'],{'FIT:fixture':1,'TUNE:fixture':1})
            self.assertFalse((root/'out/BUNDLE_MANIFEST.json').exists())
            for split,rid in (('FIT','a'),('TUNE','b')):
                saved=[json.loads(s) for s in (root/'out'/f'{split}_TARGETS.jsonl').read_text().splitlines()]
                self.assertEqual([r['record_id'] for r in saved],[rid])
                self.assertEqual(result['outputs'][f'{split}_TARGETS.jsonl'],file_hash(root/'out'/f'{split}_TARGETS.jsonl'))
            with self.assertRaises(FileExistsError):
                self.p.publish_targets(records,locators,{str(path):file_hash(path)},root/'out',expected_counts=result['counts'])


if __name__=='__main__':unittest.main()
