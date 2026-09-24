import importlib
import tempfile
import unittest
from pathlib import Path
import numpy as np

from timeline_v2.fixed_evidence.data import _memory


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_memory.export'),
                             'current schema exporter is missing')
        self.e = importlib.import_module('timeline_v2.fixed_memory.export')

    def fixture(self):
        r = dict(record_id='q', input_sha256='a'*64,
                 request={'origin': '2020-02-01T00:00:00Z', 'texts': [{'source_id': 's'}], 'forecast_offsets_hours': [0., 1.]})
        donor = dict(record_id='d', origin='2020-01-01T00:00:00Z',
                     source_available_at='2020-01-01T00:00:00Z', outcome_available_at='2020-01-02T00:00:00Z')
        f = dict(scale=np.float32(10), base_q=np.array([[0., 0.], [20., 21.], [30., 31.]]))
        result = dict(memory=np.array([2., 0.]), dispersion=np.array([.5, 0.]),
                      effective_count=np.array([1., 0.]), mask=np.array([True, False]),
                      weights=np.array([[1.], [0.]]))
        row = self.e.make_binding(r, f, result, [donor], revision='v1', reference_id='reference', query_hash='b'*64)
        return r, row

    def test_physical_scaling_and_original_schema(self):
        r, row = self.fixture()
        self.assertEqual(row['values'], [20., None])
        self.assertEqual(row['dispersion'], [5., None])
        self.assertEqual(row['effective_count'], [1., None])
        self.assertEqual(row['reference'], [20., 21.])
        _memory(row, r, {'memory': {'revision': 'v1', 'reference_id': 'reference'}})
        self.e.validate_weights(row)

    def test_future_donor_and_bad_weight_sum_rejected(self):
        r, row = self.fixture()
        row['donors'][0]['outcome_available_at'] = '2020-03-01T00:00:00Z'
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            _memory(row, r, {'memory': {'revision': 'v1', 'reference_id': 'reference'}})
        row['weights'][0] = [.7]
        with self.assertRaisesRegex(ValueError, 'sum'):
            self.e.validate_weights(row)

    def test_unsupported_weight_must_be_zero(self):
        _, row = self.fixture(); row['weights'][1] = [.1]
        with self.assertRaisesRegex(ValueError, 'sum'):
            self.e.validate_weights(row)

    def test_exclusive_publication_preserves_completed_output(self):
        from timeline_v2.fixed_memory.source import write_json
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'receipt.json'
            write_json(p, {'version': 1})
            with self.assertRaisesRegex(ValueError, 'immutable'):
                write_json(p, {'version': 2})
            self.assertIn('1', p.read_text())

    def test_independent_reconstruction_uses_declared_float32_arithmetic(self):
        import torch
        from test_fixed_memory_geometry import record
        query = record('q', 20)
        records = {f'd{i}': record(f'd{i}', 3) for i in range(16)}
        residual = torch.tensor([1e8]+[1.]*14+[-1e8], dtype=torch.float32)
        weights = torch.full((16,), 1/16, dtype=torch.float32)
        mean = (weights*residual).sum()
        dispersion = ((weights*(residual-mean).square()).sum()+1e-12).sqrt()-1e-6
        feature = dict(scale=np.asarray(1., np.float32), base_q=np.zeros((3, 1), np.float32),
                       hours=np.array([24.], np.float32), text_present=np.asarray(True))
        targets = {f'd{i}': {'values': [[float(v)]], 'mask': [[True]]} for i, v in enumerate(residual)}
        row = dict(record_id='q', hours=[24.], values=[float(mean)], dispersion=[float(dispersion)],
                   mask=[True], weights=[weights.tolist()], effective_count=[16.],
                   donors=[self.e.donor_descriptor(r) for r in records.values()])
        self.e.audit_response(row, query, feature, records, {rid: feature for rid in records}, targets)
