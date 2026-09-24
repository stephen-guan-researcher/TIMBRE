"""Exact source binding, untruncated tokens, and resumable immutable E files."""
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model


def source(sid='first', text='alpha beta gamma'):
    return dict(source_id=sid, text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                issued_at='2020-01-01T00:00:00Z', available_at='2020-01-01T00:00:00Z',
                availability_kind='dataset_publication_proxy', source_set=[sid],
                encoding_status='pending_fixed_encoder_binding')


def tokenizer():
    tok = Tokenizer(WordLevel({'[UNK]':0, '[PAD]':1, 'alpha':2, 'beta':3, 'gamma':4}, unk_token='[UNK]'))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='[UNK]', pad_token='[PAD]', padding_side='left')


class TextCacheTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.prepare_fixed_evidence_text'),
                             'fixed full-token cache exporter missing')
        self.p = importlib.import_module('scripts.prepare_fixed_evidence_text')

    def test_exact_bodies_share_encoding_but_keep_both_source_identities(self):
        sources = [source(), source('second')]
        before = deepcopy(sources)
        features = self.p.tokenize_sources(sources, tokenizer(), 8)
        self.assertEqual(sources, before)
        self.assertEqual(len(features), 1)
        self.assertEqual(next(iter(features.values()))['input_ids'], [2, 3, 4])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            h, feature = next(iter(features.items()))
            values = np.tile(np.array([.6, .8], dtype=np.float32), (3, 1))
            entry = self.p.store_feature(root, h, feature, values, 'a'*64)
            config = dict(encoder_revision='fixed', tokenizer_revision='fixed', dimension=2, representation='tokens')
            views = self.p.bind_sources(sources, {h:entry}, config)
            self.assertEqual([v['source_id'] for v in views], ['first', 'second'])
            self.assertEqual([v['source_set'] for v in views], [['first'], ['second']])
            self.assertEqual(views[0]['encoding']['path'], views[1]['encoding']['path'])
            self.assertEqual(views[0]['token_mask'], [True, True, True])
            self.assertNotIn('encoding_status', views[0])
            self.assertFalse((root/'BUNDLE_MANIFEST.json').exists())

    def test_no_truncation_and_source_conflicts_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'length'):
            self.p.tokenize_sources([source()], tokenizer(), 2)
        bad = source(); bad['text'] += ' gamma'
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.p.tokenize_sources([bad], tokenizer(), 8)
        with self.assertRaisesRegex(ValueError, 'duplicate|conflict'):
            self.p.tokenize_sources([source(), source(text='alpha')], tokenizer(), 8)

    def test_actual_qwen_batch_matches_unpadded_all_token_representation(self):
        torch.manual_seed(17)
        config = Qwen3Config(vocab_size=8, hidden_size=16, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
        config._attn_implementation = 'eager'
        model = Qwen3Model(config).eval().requires_grad_(False)
        tok = tokenizer()
        features = self.p.tokenize_sources([source(), source('short', 'alpha')], tok, 8)
        full = features[source()['text_sha256']]; short = features[source('short', 'alpha')['text_sha256']]
        together = self.p.encode_batch(model, tok, [full, short], 'cpu', pad_to=4)
        alone = self.p.encode_batch(model, tok, [short], 'cpu', pad_to=1)[0]
        self.assertEqual(together[0].shape, (3, 16)); self.assertEqual(together[1].shape, (1, 16))
        np.testing.assert_allclose(together[1], alone, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(together[0], axis=1), [1., 1., 1.], atol=1e-6)
        with self.assertRaisesRegex(ValueError, 'frozen|eval'):
            self.p.encode_batch(model.train(), tok, [full], 'cpu', pad_to=3)

    def test_resume_authenticates_values_tokens_and_protocol_and_never_overwrites(self):
        feature = {'input_ids':[2, 3], 'attention_mask':[1, 1]}; h = 'b'*64
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); values = np.array([[.6, .8], [.8, .6]], np.float32)
            entry = self.p.store_feature(root, h, feature, values, 'a'*64)
            self.assertEqual(self.p.read_feature(root, h, feature, 'a'*64), entry)
            with self.assertRaises(FileExistsError):
                self.p.store_feature(root, h, feature, values, 'a'*64)
            with self.assertRaisesRegex(ValueError, 'protocol|identity'):
                self.p.read_feature(root, h, feature, 'c'*64)
            with self.assertRaisesRegex(ValueError, 'token|identity'):
                self.p.read_feature(root, h, {'input_ids':[2, 4], 'attention_mask':[1, 1]}, 'a'*64)
            with (root/entry['path']).open('ab') as f: f.write(b'corruption')
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.p.read_feature(root, h, feature, 'a'*64)

    def test_invalid_feature_arrays_are_not_published(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); feature = {'input_ids':[2, 3], 'attention_mask':[1, 1]}
            for values in [np.ones((1, 2)), np.zeros((2, 2)), np.full((2, 2), np.nan)]:
                with self.assertRaises(ValueError):
                    self.p.store_feature(root, 'b'*64, feature, values, 'a'*64)
            self.assertFalse(list(root.rglob('*.npy')))


if __name__ == '__main__': unittest.main()
