"""Source relations are learned downstream; fixed upstream objects stay intact."""
from dataclasses import replace
import importlib
from pathlib import Path
import tempfile
import unittest

import torch

from tests.test_fixed_evidence_data import fixture_objects,publish_fixture
from timeline_v2.fixed_evidence.data import load_bundle,build_evidence

ROOT=Path(__file__).resolve().parents[1]


def evidence(root):
    publish_fixture(root,fixture_objects(root))
    return build_evidence(load_bundle(root),['a:1'])


def repeated(e,copies,known=True):
    # Copy full document views, with different document IDs but the same
    # confirmed origin set, availability and representation. Not paraphrases.
    return replace(e,text=e.text.repeat(1,copies,1),text_mask=e.text_mask.repeat(1,copies),
        document_ids=(tuple(f'copy:{j}' for j in range(copies) for _ in range(e.text.shape[1])),),
        source_sets=(tuple(('same-origin',) if known else None for _ in range(e.text.shape[1]*copies)),),
        available_at=e.available_at.repeat(1,copies))


class RelationsTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'timeline_v2/fixed_evidence/relations.py').exists(),'source relations implementation missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.relations')
        torch.set_num_threads(2);torch.manual_seed(22)

    def test_confirmed_duplicate_documents_do_not_amplify_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            e=evidence(Path(d));m=self.p.SourceRelations(text_dim=4,width=8,heads=2)
            one=m(repeated(e,1));four=m(repeated(e,4))
            torch.testing.assert_close(one.values,four.values,rtol=0,atol=0)
            self.assertEqual(one.source_sets,four.source_sets)
            self.assertEqual(one.view_ids.tolist(),four.view_ids.tolist())
            self.assertEqual(one.mask.tolist(),four.mask.tolist())

    def test_unknown_or_different_source_sets_never_merge(self):
        with tempfile.TemporaryDirectory() as d:
            e=evidence(Path(d));m=self.p.SourceRelations(text_dim=4,width=8,heads=2)
            self.assertEqual(int((m(repeated(e,4,False)).view_ids==0).sum()),8)
            different=repeated(e,4)
            different=replace(different,source_sets=(tuple((f'origin:{i//2}',) for i in range(8)),))
            self.assertEqual(int((m(different).view_ids==0).sum()),8)

    def test_equal_tokens_within_one_document_are_not_deduplicated(self):
        with tempfile.TemporaryDirectory() as d:
            e=evidence(Path(d));m=self.p.SourceRelations(text_dim=4,width=8,heads=2)
            same=replace(e,text=e.text[:,:1].repeat(1,2,1),text_mask=torch.ones((1,2),dtype=torch.bool))
            out=m(same);self.assertEqual(int(((out.view_ids==0)&out.mask).sum()),2)

    def test_views_missingness_relations_and_upstream_weights_are_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            e=evidence(Path(d));m=self.p.SourceRelations(text_dim=4,width=8,heads=2)
            original=e.memory.clone();weights=e.memory_receipts[0]['weights']
            out=m(e)
            self.assertEqual(set(out.view_ids[0].tolist()),{0,1,2})
            self.assertEqual(int((out.mask & (out.view_ids==1)).sum()),2)
            self.assertEqual(int((out.mask & (out.view_ids==2)).sum()),2)
            self.assertFalse(out.reference_mask.any())
            torch.testing.assert_close(e.memory,original,rtol=0,atol=0)
            self.assertEqual(weights,e.memory_receipts[0]['weights'])
            # 0 same/overlapping known origin, 1 known-disjoint, 2 unknown.
            relation=self.p.source_relation_codes([('a',),('a','b'),('c',),None])
            self.assertEqual(relation.tolist(),[[0,0,1,2],[0,0,1,2],[1,1,0,2],[2,2,2,2]])

    def test_all_masked_evidence_has_finite_zero_values_and_visible_nan_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            e=evidence(Path(d));m=self.p.SourceRelations(text_dim=4,width=8,heads=2)
            empty=replace(e,text_mask=torch.zeros_like(e.text_mask),score_status=torch.ones_like(e.score_status),memory_mask=torch.zeros_like(e.memory_mask))
            out=m(empty);self.assertFalse(out.mask.any());self.assertEqual(out.values.abs().sum().item(),0)
            bad=e.text.clone();bad[0,0,0]=float('nan')
            with self.assertRaisesRegex(ValueError,'nonfinite'):m(replace(e,text=bad))

    def test_relation_reading_is_trainable_without_upstream_gradients(self):
        with tempfile.TemporaryDirectory() as d:
            e=evidence(Path(d));m=self.p.SourceRelations(text_dim=4,width=8,heads=2)
            out=m(e);out.values.square().sum().backward()
            self.assertIsNotNone(m.relation_bias.grad)
            self.assertTrue(torch.isfinite(m.relation_bias.grad).all())
            self.assertGreater(m.relation_bias.grad.abs().sum().item(),0)
            self.assertIsNone(e.text.grad);self.assertIsNone(e.memory.grad)


if __name__=='__main__':unittest.main()
