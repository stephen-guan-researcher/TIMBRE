import importlib
import tempfile
import unittest
from pathlib import Path

from timeline_v2.fixed_memory.features import feature_path


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_memory.recovery'),
                             'interrupted-publication recovery is missing')
        self.m = importlib.import_module('timeline_v2.fixed_memory.recovery')

    def test_orphan_is_retained_but_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as d:
            p = feature_path(d, 'r'); p.parent.mkdir(parents=True); p.write_bytes(b'untrusted bytes')
            result = self.m.recover_features(d, [{'record_id': 'r'}])
            self.assertFalse(p.exists())
            self.assertEqual(len(result), 1)
            self.assertEqual(Path(result[0]['quarantined']).read_bytes(), b'untrusted bytes')
            self.assertEqual(self.m.recover_features(d, [{'record_id': 'r'}]), [])

    def test_committed_file_is_untouched_and_missing_committed_file_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'snapshot.pt'; receipt = p.with_suffix('.json')
            p.write_bytes(b'checkpoint'); receipt.write_text('receipt')
            self.assertIsNone(self.m.quarantine_uncommitted(p, receipt, d))
            self.assertEqual(p.read_bytes(), b'checkpoint')
            p.unlink()
            with self.assertRaisesRegex(ValueError, 'committed'):
                self.m.quarantine_uncommitted(p, receipt, d)

    def test_completed_cache_with_missing_sidecar_is_corruption_not_orphan(self):
        with tempfile.TemporaryDirectory() as d:
            p = feature_path(d, 'r'); p.parent.mkdir(parents=True); p.write_bytes(b'published')
            (Path(d)/'FEATURES.json').write_text('{"features":{"r":{}}}')
            with self.assertRaisesRegex(ValueError, 'completed'):
                self.m.recover_features(d, [{'record_id': 'r'}])
            self.assertEqual(p.read_bytes(), b'published')
