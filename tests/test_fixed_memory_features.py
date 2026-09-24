import importlib
import tempfile
import unittest
from pathlib import Path
import numpy as np


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_memory.source'),
                             'authenticated memory sources are missing')
        self.s = importlib.import_module('timeline_v2.fixed_memory.source')
        self.f = importlib.import_module('timeline_v2.fixed_memory.features')

    def test_pin_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'source'; p.write_text('one')
            pins = {str(p): self.s.sha(p)}
            self.s.verify_pins(pins)
            p.write_text('two')
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.s.verify_pins(pins)

    def test_target_segregation_and_identity(self):
        r = {'record_id': 'a', 'split': 'TUNE', 'target_times': ['x']}
        target = {'record_id': 'a', 'target_times': ['x'], 'values': [[2]], 'mask': [[True]]}
        with self.assertRaisesRegex(ValueError, 'FIT'):
            self.s.validate_fit_target(r, target)
        r['split'] = 'FIT'; target['record_id'] = 'b'
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.s.validate_fit_target(r, target)

    def test_feature_cache_authenticates_content_and_binding(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'one.npz'
            self.f.save_feature(p, 'binding', {'x': np.array([1, 2], np.float32)})
            np.testing.assert_equal(self.f.read_feature(p, 'binding')['x'], [1, 2])
            with self.assertRaisesRegex(ValueError, 'binding'):
                self.f.read_feature(p, 'other')
            np.savez(p, x=np.array([9, 9]))
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.f.read_feature(p, 'binding')

    def test_text_pooling_keeps_missing_explicit(self):
        np.testing.assert_array_equal(self.f.pool_text_keys([], 3), [0, 0, 0])
        np.testing.assert_allclose(self.f.pool_text_keys([np.array([3., 0, 0]),
                                                         np.array([0., 3, 0])], 3),
                                   [2**-.5, 2**-.5, 0], atol=1e-7)
