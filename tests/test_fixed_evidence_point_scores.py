"""Two native score fields are not four fields with invented interval bounds."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from tests.test_fixed_evidence_data import fixture_objects, publish_fixture, file_hash
from tests.test_fixed_evidence_cache import model as numeric_model
from tests.test_fixed_evidence_training import run_fixture
from timeline_v2.fixed_evidence.data import load_bundle, build_evidence
from timeline_v2.fixed_evidence.cache import encode_numeric
from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster
from timeline_v2.fixed_evidence.relations import SourceRelations
from timeline_v2.fixed_evidence.experiment import train_run


def point_objects(root):
    objects = fixture_objects(root)
    for row in objects['scores']:
        row['values'] = [[None, 0], [0, .5], [.2, .95]]
    return objects


def publish_points(root, objects=None, *, semantic=True):
    manifest = publish_fixture(root, point_objects(root) if objects is None else objects,
                               semantic=semantic)
    manifest['score']['fields'] = ['score', 'confidence']
    (root/'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest))
    return manifest


class PointScoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def load_points(self, root):
        # The old implementation rejects this legitimate declared layout.
        # Turn that rejection into an assertion explaining the contract break.
        try:
            return load_bundle(root)
        except ValueError as exc:
            self.fail(f'native point/confidence layout must load without invented bounds: {exc}')

    def test_declared_native_fields_preserve_confidence_and_unknown_without_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); publish_points(root)
            before = file_hash(root/'SCORE_BINDINGS.jsonl')
            e = build_evidence(self.load_points(root), ['a:1'])
            self.assertEqual(e.score_values.shape, (1, 3, 2))
            torch.testing.assert_close(e.score_values,
                torch.tensor([[[0., 0.], [0., .5], [.2, .95]]]), rtol=0, atol=0)
            self.assertEqual(e.score_status.tolist(), [[1, 2, 3]])
            self.assertEqual(e.score_receipts[0]['values'][0], (None, 0))
            self.assertEqual(file_hash(root/'SCORE_BINDINGS.jsonl'), before)

    def test_point_layout_keeps_unknown_missing_and_range_guards(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); publish_points(root); self.load_points(root)
            for status, values in [('unknown', [.1, 0]), ('unknown', [None, .1]),
                                   ('missing', [None, 0]), ('neutral', [0, 0]),
                                   ('inferred', [0, .4]), ('inferred', [.2, 1.01]),
                                   ('inferred', [1.01, .5]), ('inferred', [.2, True]),
                                   ('inferred', [.2, .5, 0, 1])]:
                with self.subTest(status=status, values=values):
                    objects = point_objects(root)
                    objects['scores'][0]['status'][2] = status
                    objects['scores'][0]['values'][2] = values
                    publish_points(root, objects)
                    with self.assertRaises(ValueError): load_bundle(root)

    def test_layout_does_not_waive_semantic_or_input_identity_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); publish_points(root); self.load_points(root)
            publish_points(root, semantic=False)
            with self.assertRaisesRegex(ValueError, 'semantic'): load_bundle(root)
            objects = point_objects(root); objects['scores'][0]['input_sha256'] = '0'*64
            publish_points(root, objects)
            with self.assertRaisesRegex(ValueError, 'input_sha256'): load_bundle(root)

    def test_original_four_field_confidence_and_interval_limits_are_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); objects = fixture_objects(root)
            publish_fixture(root, objects); load_bundle(root)
            for values in ([.2, .95, -.1, .4], [.2, .4, .3, .4],
                           [.2, .4, -.1, .1], [.2, .4, None, None]):
                with self.subTest(values=values):
                    objects['scores'][0]['values'][2] = values
                    publish_fixture(root, objects)
                    with self.assertRaisesRegex(ValueError, 'confidence|lower|upper'):
                        load_bundle(root)

    def test_field_order_and_calendar_feature_vectors_are_not_interchangeable(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); publish_points(root); self.load_points(root)
            for fields in (['confidence', 'score'], ['score', 'confidence', 'upper'],
                           ['relevance', 'impact5', 'impact15', 'impact30',
                            'confidence5', 'confidence15', 'confidence30']):
                with self.subTest(fields=fields):
                    manifest = publish_points(root); manifest['score']['fields'] = fields
                    (root/'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, 'score fields'): load_bundle(root)

    def test_relations_read_two_fields_with_trainable_finite_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); publish_points(root)
            e = build_evidence(self.load_points(root), ['a:1'])
            original = e.score_values.clone()
            m = SourceRelations(text_dim=4, width=8, heads=2, score_dim=2)
            out = m(e); out.values.square().sum().backward()
            self.assertEqual(int((out.mask & (out.view_ids == 1)).sum()), 2)
            self.assertTrue(torch.isfinite(out.values).all())
            self.assertGreater(m.score_projection.weight.grad.abs().sum().item(), 0)
            torch.testing.assert_close(e.score_values, original, rtol=0, atol=0)
            hidden = replace(e, score_status=torch.ones_like(e.score_status))
            self.assertFalse((m(hidden).mask & (m(hidden).view_ids == 1)).any())
            with self.assertRaisesRegex(ValueError, 'score.*shape|score.*dimension'):
                SourceRelations(text_dim=4, width=8, heads=2)(e)

    def test_point_model_roundtrip_and_mismatched_layout_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); publish_points(root)
            e = build_evidence(self.load_points(root), ['a:1']); base = numeric_model()
            cache = encode_numeric(base, e)
            config = dict(text_dim=4, width=8, heads=2, u_dim=4, score_dim=2)
            m = FixedEvidenceForecaster(base, config)
            with torch.no_grad(): m.fusion.output.weight.normal_(std=.02)
            out = m(e, cache)
            out.median.square().mean().backward()
            self.assertGreater(m.relations.score_projection.weight.grad.abs().sum().item(), 0)
            self.assertTrue(torch.isfinite(out.quantiles).all())
            path = root/'adapter.pt'; m.save_adapter(path)
            restored = FixedEvidenceForecaster.load_adapter(base, path)
            self.assertEqual(restored.config.score_dim, 2)
            torch.testing.assert_close(restored(e, cache).quantiles, out.quantiles, rtol=0, atol=0)
            wrong = {**config, 'score_dim': 4, 'arm': 'SHARED_BASE'}
            with self.assertRaisesRegex(ValueError, 'score.*dimension|score.*shape'):
                FixedEvidenceForecaster(base, wrong)(e, cache)

    def test_runner_preserves_point_layout_through_update_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); data, model, config = run_fixture(root)
            publish_points(data); self.load_points(data)
            model['score_dim'] = 2; config['max_updates'] = 2
            partial = train_run(data, model, config, root/'partial', stop_after=1)
            parent = root/'partial/RESULT.json'
            result = train_run(data, model, config, root/'resumed',
                               resume=dict(path=str(parent), sha256=file_hash(parent)))
            self.assertEqual(partial['progress']['updates'], 1)
            self.assertEqual(result['progress']['updates'], 2)
            self.assertEqual(result['model_config']['score_dim'], 2)
            self.assertEqual(result['status'], 'completed')
            self.assertFalse(result['formal_experiments_allowed'])

    def test_runner_rejects_wrong_layout_before_target_file_access(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); data, model, config = run_fixture(root)
            publish_points(data); self.load_points(data)
            # A mismatch must be caught before even trying to open FIT labels.
            (data/'FIT_TARGETS.jsonl').unlink()
            with self.assertRaisesRegex(ValueError, 'score.*dimension|score.*fields'):
                train_run(data, model, config, root/'bad')
            self.assertFalse((root/'bad').exists())


if __name__ == '__main__': unittest.main()
