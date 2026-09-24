import importlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_memory.learn'),
                             'original-memory learning adapter is missing')
        self.m = importlib.import_module('timeline_v2.fixed_memory.learn')
        torch.set_num_threads(1)

    def batch(self):
        rng = np.random.default_rng(23)
        return dict(base_q=torch.tensor(np.sort(rng.normal(size=(2, 3, 3)), axis=1), dtype=torch.float32),
            hidden=torch.tensor(rng.normal(size=(2, 1, 4)), dtype=torch.float32),
            lead_days=torch.tensor([[1., 2., 3.]]*2), scale=torch.ones(2),
            case_residuals=torch.tensor([[[1., 2., 3.], [4., 5., 6.]]]*2),
            case_match=torch.tensor(rng.normal(size=(2, 2, 4)), dtype=torch.float32),
            case_support=torch.tensor([[[True, False, False], [True, True, False]]]*2),
            case_groups=torch.tensor([[0, 1]]*2))

    def test_sparse_leads_keep_exact_original_weighting_and_zero_mask(self):
        model = self.m.new_model(hidden_dim=4, width=8, seed=7)
        b = self.batch(); out = self.m.memory_forward(model, b)
        self.assertEqual(out['mask'].tolist(), [[True, True, False]]*2)
        torch.testing.assert_close(out['memory'][:, 1], torch.tensor([5., 5.]))
        torch.testing.assert_close(out['memory'][:, 2], torch.zeros(2))
        torch.testing.assert_close(out['weights'].sum(-1), out['mask'].float())
        query = model._lead_query(b['base_q'], b['hidden'], b['lead_days'], b['scale'])
        expected = model.memory(query[:, :1], b['case_residuals'][:, :, :1],
                                 b['case_match'], b['case_support'][:, :, 0],
                                 case_groups=b['case_groups'])
        torch.testing.assert_close(out['weights'][:, :1], expected['weights'])

    def test_optimizer_updates_existing_query_and_reranker_and_reload(self):
        model = self.m.new_model(hidden_dim=4, width=8, seed=7)
        b = self.batch()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        for _ in range(8):
            out = self.m.memory_forward(model, b)
            loss = (out['memory'][:, 0]-4.).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        for prefix in ('numeric.', 'lead.', 'memory.'):
            self.assertTrue(any(not torch.equal(v, before[k]) for k, v in model.state_dict().items()
                                if k.startswith(prefix)), prefix)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()
                            if not k.startswith(('numeric.', 'lead.', 'memory.'))))
        clone = self.m.new_model(hidden_dim=4, width=8, seed=7)
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(self.m.memory_forward(model, b)['memory'],
                                   self.m.memory_forward(clone, b)['memory'], rtol=0, atol=0)

    def test_checkpoint_cutoff_is_strict(self):
        snapshot = {'status': 'trained', 'available_at': '2020-01-03T00:00:00Z'}
        self.assertFalse(self.m.snapshot_available(snapshot, '2020-01-03T00:00:00Z'))
        self.assertTrue(self.m.snapshot_available(snapshot, '2020-01-04T00:00:00Z'))
        snapshot['status'] = 'insufficient_training_support'
        self.assertFalse(self.m.snapshot_available(snapshot, '2020-01-04T00:00:00Z'))

    def test_inference_rejects_query_outcomes(self):
        model = self.m.new_model(hidden_dim=4, width=8, seed=7)
        b = self.batch(); b['target'] = torch.ones(2, 3)
        with self.assertRaisesRegex(ValueError, 'input'):
            self.m.memory_forward(model, b)

    def test_missing_text_query_and_donor_cannot_claim_text_memory(self):
        from test_fixed_memory_geometry import record
        rows = [record('d', 3), record('q', 8, split='TUNE')]
        def feature(present):
            return dict(base_q=np.array([[0.], [1.], [2.]], np.float32), hidden=np.ones((1, 4), np.float32),
                num_key=np.ones(4, np.float32)/2, text_key=np.zeros(3, np.float32),
                text_present=np.asarray(present), scale=np.asarray(1., np.float32), hours=np.array([24.], np.float32))
        targets = {'d': {'values': [[5.]], 'mask': [[True]]}}
        for donor_text, query_text in ((True, False), (False, True)):
            features = {'d': feature(donor_text), 'q': feature(query_text)}
            packed, neighbors, _, _ = self.m.prepare_group(rows, features, targets, top_k=2)
            self.assertFalse(packed['case_support'][1].any())
            self.assertEqual(neighbors[1].tolist(), [-1, -1])
