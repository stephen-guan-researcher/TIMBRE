"""Regression checks for fixed-window semantic time filtering."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / 'scripts/prepare_qwen_future_cohort.py'


class FutureCohortTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.exists(), 'semantic cohort implementation is missing')
        spec = importlib.util.spec_from_file_location('future_cohort_tested', MODULE)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def audit(self, text, origin='2004-07-06T00:00:00Z', available='2004-07-04T00:00:00Z'):
        result = self.mod.audit_text_time(text, available, origin)
        self.assertFalse(result['availability_certified'])
        self.assertFalse(result['semantic_completeness_certified'])
        self.assertEqual(result['available_at'], available)
        return result

    def test_known_month_end_retrospective(self):
        self.assertFalse(self.audit('The contiguous United States experienced wildfires in July 2004, with fire activity decreasing towards the end of the month due to precipitation.')['eligible'])

    def test_known_crossyear_winter(self):
        self.assertFalse(self.audit('The continental United States experienced extreme weather conditions, including a snowstorm in 1964 and cold temperatures in 2003-2004, with every state in the continental U.S. and Canada experiencing at least one night of below freezing temperature during the winter.', '2004-01-06T00:00:00Z', '2004-01-04T00:00:00Z')['eligible'])

    def test_year_citation_not_forced_to_year_end(self):
        for text in ['According to the 2004 report, drought is monitored weekly.', 'The source is the 2004 Climate Report.', 'Farmers receive payments in 2004.']:
            result = self.audit(text)
            self.assertTrue(result['eligible'], result)
            self.assertIn('year_only_publication_proxy_unresolved', result['reasons'])

    def test_local_future_plan_allowed(self):
        for text in ['In July an agency announced a plan to open the plant in December 2004.', 'The plant is scheduled to open on December 12, 2004.', 'Output is forecast to rise in December 2004.']:
            self.assertTrue(self.audit(text)['eligible'], text)

    def test_same_future_event_completed_rejected(self):
        for text in ['The plant opened in December 2004.', 'In December 2004 the plant was completed.', 'The plant had opened by December 12, 2004.']:
            self.assertFalse(self.audit(text)['eligible'], text)

    def test_unrelated_forecast_does_not_excuse_realized_event(self):
        for text in ['A forecast was published and the plant was completed in December 2004.', 'The forecast predicted recovery, but the plant opened in December 2004.', 'Demand is forecast to rise while production reached a record in December 2004.', 'Demand is expected to rise and production reached a record in December 2004.']:
            self.assertFalse(self.audit(text)['eligible'], text)

    def test_explicit_day_and_month_future_fact(self):
        for text in ['On 2004-07-20 demand rose.', 'On July 20, 2004 demand rose.', 'On 20 July 2004 demand rose.', 'Demand in August 2004 was high.', 'Demand rose on July 20.']:
            self.assertFalse(self.audit(text)['eligible'], text)

    def test_annual_summary_quarantined_but_past_year_allowed(self):
        self.assertFalse(self.audit('Total annual production in 2004 reached a record.')['eligible'])
        self.assertTrue(self.audit('Total annual production in 2003 reached a record.')['eligible'])

    def test_available_timestamp_future_and_invalid_date(self):
        self.assertFalse(self.audit('Current observation.', available='2004-07-07T00:00:00Z')['eligible'])
        self.assertFalse(self.audit('Demand rose on February 31, 2004.')['eligible'])

    def test_selection_preserves_dates_and_empty_windows(self):
        docs = [dict(source_id='bad', issued_at='2004-06-28T00:00:00Z', available_at='2004-07-04T00:00:00Z', text='Fires decreased towards the end of July 2004.')]
        before = copy.deepcopy(docs)
        selected, audit = self.mod.select_text(docs, '2004-07-06T00:00:00Z', 90)
        self.assertIsNone(selected)
        self.assertEqual(docs, before)
        self.assertEqual(audit['no_text_reason'], 'all_in_lookback_candidates_quarantined')
        docs.insert(0, dict(source_id='good', issued_at='2004-06-20T00:00:00Z', available_at='2004-06-27T00:00:00Z', text='The 2004 report describes drought monitoring.'))
        selected, audit = self.mod.select_text(docs, '2004-07-06T00:00:00Z', 90)
        self.assertEqual(selected['source_id'], 'good')
        self.assertEqual(selected['available_at'], '2004-06-27T00:00:00Z')

    def test_real_may_climate_summaries_are_not_modal_predictions(self):
        examples = [
            ('In May 2005, 12 states in the contiguous U.S. had much above normal precipitation, while 15 states had much below normal precipitation.', '2005-05-15T00:00:00Z', '2005-05-17T00:00:00Z'),
            ('The main storm track in May 2011 kept to the northern states, resulting in heavy rain, violent weather, and large temperature swings across parts of the country.', '2011-05-22T00:00:00Z', '2011-05-24T00:00:00Z'),
            ('The contiguous United States experienced record-breaking temperature, precipitation, and drought in May 2015.', '2015-05-10T00:00:00Z', '2015-05-12T00:00:00Z'),
            ('May 2017 was generally drier than normal across the western half of the contiguous U.S.', '2017-05-28T00:00:00Z', '2017-05-30T00:00:00Z'),
        ]
        for text, available, origin in examples:
            for version in (text, text.upper(), text.lower()):
                result = self.audit(version, origin=origin, available=available)
                self.assertFalse(result['eligible'], version)
                self.assertFalse(any(m.get('explicitly_prospective') for m in result['temporal_mentions']))

    def test_real_health_interval_with_year_on_final_endpoint(self):
        text = 'There was an update on influenza activity in the United States and worldwide from May 22 to September 10, 2016.'
        result = self.audit(text, origin='2016-05-23T00:00:00Z', available='2016-05-22T00:00:00Z')
        self.assertFalse(result['eligible'])
        ranges = [m for m in result['temporal_mentions'] if m['kind'] == 'explicit_day_range']
        self.assertEqual(len(ranges), 1)
        self.assertEqual(ranges[0]['interval_start'], '2016-05-22T00:00:00Z')
        self.assertEqual(ranges[0]['interval_end'], '2016-09-10T00:00:00Z')

    def test_modal_may_with_verb_and_scheduled_for_remain_prospective(self):
        for text in ['Demand may rise in December 2004.', 'The plant may be opened in December 2004.', 'The Air Sampling Technician Initial course is scheduled for May 23-24, 2024, in New York, NY.']:
            self.assertTrue(self.audit(text)['eligible'], text)

    def test_as_of_month_is_unresolved_not_completed_month_or_forecast(self):
        text = 'As of May 2004, oil prices were near a record high, with prices at U.S. gas pumps surging.'
        result = self.audit(text, origin='2004-05-17T00:00:00Z', available='2004-05-16T00:00:00Z')
        self.assertTrue(result['eligible'])
        self.assertIn('as_of_month_publication_proxy_unresolved', result['reasons'])
        self.assertFalse(any(m.get('explicitly_prospective') for m in result['temporal_mentions']))

    def test_specific_unproven_scheduled_sources_are_quarantined(self):
        ids = ['Environment:Environment_search:1159', 'Environment:Environment_search:1455', 'Environment:Environment_search:1499']
        for source_id in ids:
            bad = dict(source_id=source_id, issued_at='2002-04-01T00:00:00Z', available_at='2002-04-07T00:00:00Z', text='Air Quality Awareness Week is scheduled for May 6-10, 2024.')
            good = dict(source_id='Environment:earlier', issued_at='2002-03-25T00:00:00Z', available_at='2002-03-31T00:00:00Z', text='The agency monitors air quality.')
            self.assertTrue(self.mod.audit_text_time(bad['text'], bad['available_at'], '2002-04-11T00:00:00Z')['eligible'])
            selected, audit = self.mod.select_text([good, bad], '2002-04-11T00:00:00Z', 30)
            self.assertEqual(selected['source_id'], good['source_id'])
            rejected = audit['rejected_candidates'][0]['audit']
            self.assertIn('unresolved_scheduled_event_provenance', rejected['reasons'])
            self.assertFalse(rejected['source_provenance_quarantine']['proven_retrospective_leakage'])
            selected, audit = self.mod.select_text([bad], '2002-04-11T00:00:00Z', 30)
            self.assertIsNone(selected)
            self.assertEqual(audit['no_text_reason'], 'all_in_lookback_candidates_quarantined')

    def test_source_quarantine_evidence_is_bound_to_raw_text_and_dates(self):
        doc = dict(source_id='Environment:Environment_search:1159', text='The Air Sampling Technician Initial course is scheduled for May 23-24, 2024, in New York, NY.', original_source_metadata={'start_date': '2002-04-01', 'end_date': '2002-04-07'})
        self.mod.validate_quarantine_evidence(doc)
        changed = copy.deepcopy(doc)
        changed['text'] += ' changed'
        with self.assertRaises(ValueError):
            self.mod.validate_quarantine_evidence(changed)
        changed = copy.deepcopy(doc)
        changed['original_source_metadata']['end_date'] = '2002-04-08'
        with self.assertRaises(ValueError):
            self.mod.validate_quarantine_evidence(changed)

    def test_source_quarantine_does_not_blanket_reject_projections(self):
        for text in ['World fossil fuel production is expected to peak by 2050.', 'Population is expected to reach 40 million by 2015.', 'The plant is scheduled for December 2004.']:
            source = dict(source_id='unlisted_projection', issued_at='2004-06-28T00:00:00Z', available_at='2004-07-04T00:00:00Z', text=text)
            selected, audit = self.mod.select_text([source], '2004-07-06T00:00:00Z', 30)
            self.assertEqual(selected, source)
            self.assertFalse(audit['selected_audit']['availability_certified'])

    def test_named_month_end_and_origin_day_are_quarantined(self):
        for text in ['By the end of August, production had reached a record high.', 'Production rose by the end of August.', 'On July 6, 2004, the plant was opened.']:
            self.assertFalse(self.audit(text, available='2004-06-30T00:00:00Z')['eligible'], text)

    def test_raw_csv_calendar_dates_keep_original_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            path = base / 'textual' / 'Agriculture' / 'facts.csv'
            path.parent.mkdir(parents=True)
            path.write_text('start_date,end_date,fact\n2004-07-01,2004-07-04,The 2004 report describes conditions.\n')
            self.mod.SNAP = base
            docs, files, counts = self.mod.load_raw_facts('Agriculture', '2005-01-01T00:00:00Z')
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]['available_at'], '2004-07-04T00:00:00Z')
            self.assertEqual(docs[0]['original_source_metadata']['end_date'], '2004-07-04')

    def test_horizon_uses_exact_native_offsets(self):
        row = dict(record_id='monthly', origin='2004-01-01T00:00:00Z', history=[dict(time='2003-11-01T00:00:00Z'), dict(time='2003-12-01T00:00:00Z')], forecast_offsets_hours=[744, 1440, 2184])
        out = self.mod.horizon_metadata(row, 'TimeMMD', 'Agriculture', '2005-01-01T00:00:00Z')
        self.assertFalse(out['observed_day_level_target_available'])
        for h in out['calendar_horizons']:
            self.assertFalse(h['on_native_grid'])
            self.assertFalse(h['usable_as_exact_native_label'])
        row['forecast_offsets_hours'] = [24, 48, 72, 96, 120, 144]
        out = self.mod.horizon_metadata(row, 'BTC', 'BTC', '2005-01-01T00:00:00Z')
        self.assertTrue(out['observed_day_level_target_available'])
        self.assertTrue(out['calendar_horizons'][0]['usable_as_exact_native_label'])
        self.assertFalse(out['calendar_horizons'][1]['inside_native_target_span'])
        self.assertFalse(out['calendar_horizons'][1]['usable_as_exact_native_label'])

    def test_native_targets_must_remain_train(self):
        row = dict(record_id='late', origin='2004-01-01T00:00:00Z', history=[], forecast_offsets_hours=[24, 720])
        with self.assertRaises(ValueError):
            self.mod.horizon_metadata(row, 'BTC', 'BTC', '2004-01-10T00:00:00Z')

    def test_physical_lines_not_unicode_splitlines(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'rows.jsonl'
            path.write_text(json.dumps({'text': 'a\u2028b'}, ensure_ascii=False)+'\n')
            self.assertEqual(len(self.mod.read_jsonl(path)), 1)

    def test_freeze_and_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'source.csv'
            path.write_text('changed')
            with self.assertRaises(ValueError):
                self.mod.verify_sources({str(path): 'not-the-hash'})
            with self.assertRaises(FileExistsError):
                self.mod.ensure_new_output(Path(root))


class FrozenCohortIntegrationTests(unittest.TestCase):
    def test_frozen_exports_hashes_counts_and_metadata(self):
        from scripts.prepare_qwen_future_cohort import DEST, SOURCE, EXPECTED, read_jsonl, verify_sources, digest
        if not (DEST / 'REQUEST_COHORT.json').exists():
            self.skipTest('frozen cohort not yet published')
        manifest = json.loads((DEST / 'REQUEST_COHORT.json').read_text())
        self.assertNotIn('prompt_sha256', manifest)
        verify_sources(manifest['source_files'])
        verify_sources({str(DEST / name): entry['sha256'] for name, entry in manifest['outputs'].items()})
        verify_sources({str(DEST / 'JOIN_MAP.json'): manifest['join_map_sha256']})
        joins = {j['record_id']: j for j in json.loads((DEST / 'JOIN_MAP.json').read_text())}
        for family, count in EXPECTED.items():
            old, new = read_jsonl(SOURCE / f'{family}_REQUESTS.jsonl'), read_jsonl(DEST / f'{family}_REQUESTS.jsonl')
            self.assertEqual(len(new), count)
            self.assertEqual([r['record_id'] for r in new], [r['record_id'] for r in old])
            if family != 'TimeMMD':
                self.assertEqual((SOURCE / f'{family}_REQUESTS.jsonl').read_bytes(), (DEST / f'{family}_REQUESTS.jsonl').read_bytes())
            for a, b in zip(old, new):
                self.assertEqual({k: v for k, v in a.items() if k != 'texts'}, {k: v for k, v in b.items() if k != 'texts'})
                self.assertEqual(joins[b['record_id']]['input_sha256'], digest(b))
        time_audit = json.loads((DEST / 'TIME_AUDIT.json').read_text())
        self.assertLess(time_audit['counts'].get('no_text', 0), 4000, 'all-empty TimeMMD requires investigation')
        self.assertEqual(len(time_audit['windows']), 4000)
        self.assertFalse(time_audit['availability_certified'])
        horizons = read_jsonl(DEST / 'HORIZON_METADATA.jsonl')
        self.assertEqual(len(horizons), 14865)
        self.assertTrue(all(h['all_native_target_timestamps_in_train'] for h in horizons))
        for record in horizons:
            for h in record['calendar_horizons']:
                self.assertEqual(h['usable_as_exact_native_label'], h['hours'] in record['native_offsets_hours'])
            if record['native_cadence'] in ('monthly', 'weekly'):
                self.assertFalse(record['observed_day_level_target_available'])


if __name__ == '__main__':
    unittest.main()
