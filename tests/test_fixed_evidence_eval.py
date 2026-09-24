import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.fixed_evidence_eval import (
    validate_record, check_separation, compile_arms, probe_pairs,
    write_pack, verify_pack, preflight, apply_probe,
)
from scripts.fixed_evidence_eval_sources import series_panel, extract_label_metadata, nhc_window, request_source_paths


def row(rid='q', family='BTC', entity='btc', origin='2020-02-01T00:00:00Z', split='TUNE'):
    return dict(record_id=rid, family=family, entity_id=entity, group_id=entity,
                origin=origin, split=split, target_times=['2020-02-02T00:00:00Z'],
                target_available_at='2020-02-03T00:00:00Z', source_kind='proxy',
                history=[dict(time='2020-01-31T00:00:00Z', available_at=origin, value=3.)],
                text_refs=[dict(source_id='d', issued_at='2020-01-30T00:00:00Z', available_at='2020-01-31T00:00:00Z')],
                exposure='previous_development')


class EvaluationPreparationTest(unittest.TestCase):
    def test_training_manifest_auxiliary_json_is_not_a_request_stream(self):
        paths={f'/p/{f}_REQUESTS.jsonl':'hash' for f in ['BTC','AULF','TimeMMD','CAF','NHC']}
        paths['/p/PROMPT_CANDIDATES.json']='hash'
        self.assertEqual(len(request_source_paths({'source_files':paths})),5)

    def test_mismatch_rejects_inner_shape_difference(self):
        state={'E':[[1,2]],'masks':{'E':[True]}}
        donor={'E':[[3]],'masks':{'E':[True]}}
        with self.assertRaisesRegex(ValueError,'shape'):apply_probe(state,'MISMATCH_E',donor=donor)

    def test_missing_score_is_not_neutral_zero(self):
        state={'S':[[1.,2.]],'masks':{'S':[True]}}
        unknown=apply_probe(state,'MISSINGNESS',condition='S_unknown')
        self.assertEqual(unknown['masks']['S'],[False])
        with self.assertRaisesRegex(ValueError,'neutral'):
            apply_probe(state,'MISSINGNESS',condition='S_valid_neutral')
        neutral=apply_probe(state,'MISSINGNESS',condition='S_valid_neutral',neutral_score_payload=[[0.,0.]])
        self.assertEqual(neutral['masks']['S'],[True])

    def test_neutral_intervention_cannot_claim_all_missing_input_is_valid(self):
        state={'S':[[1.,2.]],'masks':{'S':[False]}}
        with self.assertRaisesRegex(ValueError,'support'):
            apply_probe(state,'MISSINGNESS',condition='S_valid_neutral',neutral_score_payload=[[0.,0.]])

    def test_non_json_tensor_payloads_are_rejected_explicitly(self):
        import numpy as np
        state={'E':np.zeros((1,2)),'masks':{'E':[True]}}
        donor={'E':np.zeros((1,3)),'masks':{'E':[True]}}
        with self.assertRaisesRegex(ValueError,'JSON'):
            apply_probe(state,'MISMATCH_E',donor=donor)

    def test_series_preparation_does_not_parse_future_target_values(self):
        values = [('2020-01-01T00:00:00Z', 0, '1'), ('2020-01-02T00:00:00Z', 1, '2')]
        values += [(f'2020-01-{i:02d}T00:00:00Z', i-1, 'SEALED_NOT_A_FLOAT') for i in range(3,9)]
        records, targets = series_panel(values, [], family='BTC', domain='BTC', freq='D', context=2,
                    fit_boundary='2020-01-03T00:00:00Z', test_boundary='2020-01-03T00:00:00Z',
                    path='/pinned/raw.csv', target_column='VALUE')
        self.assertEqual(len(records),1)
        self.assertEqual(targets[records[0]['record_id']]['rows'],list(range(2,8)))
        self.assertEqual(records[0]['target_times'][-1],'2020-01-09T00:00:00Z')
        self.assertEqual([r['value'] for r in records[0]['history']], [1.,2.])

    def test_nhc_metadata_extraction_excludes_target_values(self):
        raw = json.dumps(dict(storm_id='AL012022',advisory_number=2,split='test',
                    discussion_sha256='a'*64,valid_time='2022-06-04T00:00:00+00:00',
                    issue_time='2022-06-03T00:00:00+00:00',target_intensity_kt=99999))
        meta = extract_label_metadata(raw)
        self.assertNotIn('target_intensity_kt', meta)
        self.assertEqual(meta['advisory_number'],2)

    def test_nhc_window_excludes_post_origin_sources_and_invalid_init_times(self):
        def s(t,valid,number):
            return dict(issue_time=t, observed_value_time=valid, initial_intensity_kt=30.,
                        source_body_sha256=str(number)*64, advisory_number=number,
                        sanitized_rationale_full='wind', corrected=False)
        current=s('2022-06-03T03:00:00Z','2022-06-03T00:00:00Z',1)
        bad=s('2022-06-02T21:00:00Z','2022-06-03T00:00:00Z',2)
        future=s('2022-06-03T09:00:00Z','2022-06-03T06:00:00Z',3)
        history,texts,times=nhc_window(current,[current,bad,future])
        self.assertEqual(len(history),1)
        self.assertEqual(len(texts),1)
        self.assertEqual(times[0], '2022-06-03T06:00:00Z')

    def test_rejects_future_text_and_labels_in_input(self):
        r = row(); validate_record(r)
        r['text_refs'][0]['available_at'] = '2021-01-01T00:00:00Z'
        with self.assertRaisesRegex(ValueError, 'future'): validate_record(r)
        r = row(); r['history'][0]['y'] = 7
        with self.assertRaisesRegex(ValueError, 'label|field'): validate_record(r)

    def test_rejects_nonfinite_history_and_naive_clock(self):
        r = row(); r['history'][0]['value'] = float('nan')
        with self.assertRaises(ValueError): validate_record(r)
        r = row(); r['origin'] = '2020-02-01'
        with self.assertRaises(ValueError): validate_record(r)

    def test_split_guard_detects_target_overlap_despite_different_ids(self):
        fit = row('old', split='FIT'); tune = row('new')
        with self.assertRaisesRegex(ValueError, 'overlap'): check_separation([fit], [tune])
        fit['target_available_at'] = '2020-02-01T00:00:00Z'
        fit['target_times'] = ['2020-01-31T00:00:00Z']
        self.assertIsNone(check_separation([fit], [tune]))

    def test_storm_or_scenario_group_cannot_cross_splits(self):
        fit = row('old', family='NHC', split='FIT'); tune = row('new', family='NHC')
        fit['target_times'] = ['2019-01-01T00:00:00Z']; fit['target_available_at'] = '2019-01-02T00:00:00Z'
        with self.assertRaisesRegex(ValueError, 'group'): check_separation([fit], [tune])

    def test_ablations_preserve_intended_information_boundaries(self):
        arms = {r['arm_id']: r for r in compile_arms()}
        self.assertEqual(len(arms), 27)
        self.assertEqual(arms['NO_E']['views'], {'E':False,'S':True,'M':True})
        self.assertTrue(arms['NO_M']['legacy_postprocess'])
        self.assertFalse(arms['NO_C']['modules']['U'])
        self.assertTrue(arms['NO_U']['modules']['C'])
        self.assertTrue(arms['NO_TIME_QUERY']['physical_time_metadata'])
        self.assertTrue(arms['NO_A']['retrain'])
        self.assertFalse(arms['MISMATCH_E']['retrain'])

    def test_donors_are_asof_disjoint_and_missing_is_explicit(self):
        q = row(); donor = row('old', entity='other', origin='2020-01-20T00:00:00Z', split='FIT')
        donor['target_available_at'] = '2020-01-22T00:00:00Z'
        donor['target_times'] = ['2020-01-21T00:00:00Z']
        donor['text_refs'][0]['available_at'] = '2020-01-19T00:00:00Z'
        self.assertIsNone(probe_pairs([q], [donor])[0]['donor_id'])
        donor['text_refs'][0]['source_id'] = 'different_document'
        self.assertEqual(probe_pairs([q], [donor])[0]['donor_id'], 'old')
        donor['target_available_at'] = '2021-01-01T00:00:00Z'
        self.assertIsNone(probe_pairs([q], [donor])[0]['donor_id'])

    def test_drop_all_disables_new_views_and_tail_but_keeps_legacy(self):
        state = {'E':[1], 'S':[2], 'M':[3], 'masks':{'E':[True],'S':[True],'M':[True]},
                 'U_scales':[.5,2.], 'legacy':{'calibration':[9]}}
        out = apply_probe(state, 'DROP_ALL_NEW')
        self.assertTrue(all(not any(m) for m in out['masks'].values()))
        self.assertEqual(out['U_scales'], [1.,1.])
        self.assertEqual(out['legacy'], state['legacy'])
        self.assertTrue(state['masks']['E'][0])

    def test_pack_separates_labels_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); src=p/'src.json';src.write_text('{}')
            pack=p/'pack'
            write_pack(pack,[row()],{'d':{'source_id':'d','text':'body'}},
                       {'q':{'path':str(src),'member':'y','row':0}}, [src], [], {})
            self.assertEqual(verify_pack(pack)['records'],1)
            self.assertNotIn('target_locator', (pack/'RECORDS.jsonl').read_text())
            src.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'hash'):verify_pack(pack)

    def test_pack_refuses_misaligned_labels_or_missing_text(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'target|identity'):
                write_pack(Path(d)/'p',[row()],{'d':{'source_id':'d','text':'x'}},{},[],[],{})
            with self.assertRaisesRegex(ValueError, 'source'):
                write_pack(Path(d)/'p2',[row()],{}, {'q':{}},[],[],{})

    def test_preflight_cannot_start_without_strength_bindings_and_backend(self):
        reasons = preflight({'status':'prepared'}, {'arm_id':'NO_A','retrain':True}, {})
        self.assertIn('G3_STRONG_DEV_missing', reasons)
        self.assertIn('fixed_upstream_bindings_missing', reasons)
        self.assertIn('model_backend_missing', reasons)


if __name__ == '__main__': unittest.main()
