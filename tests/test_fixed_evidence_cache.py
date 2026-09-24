"""Real small Chronos-2 tests; no provider, downloads or real target access."""
from dataclasses import replace
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tests.test_chronos2_patch_text_fusion import backbone
from tests.test_fixed_evidence_data import canonical_hash, fixture_objects, publish_fixture
from timeline_v2.chronos2_patch_text_fusion import Chronos2PatchTextFusion
from timeline_v2.fixed_evidence.data import build_evidence, load_bundle

ROOT=Path(__file__).resolve().parents[1]


def model():
    result=Chronos2PatchTextFusion(backbone(),text_dim=4,width=8,heads=2)
    result.fixed_evidence_identity=dict(model_revision='chronos-fixed',adapter_revision='native',postprocess_revision='identity')
    return result


def multivariate_fixture(root,*,numeric_identity=None):
    objects=fixture_objects(root)
    for index,r in enumerate(objects['records']):
        r['variable_ids'].append('aux')
        r['context'].append([200,201,None,205])
        r['context_mask'].append([True,True,False,True])
        r['context_available_at'].append(r['context_available_at'][0][:])
        if r['entity_id']=='b':
            r['context']=[[120,111,None,90],[100,150,None,90]]
            for item,value in zip(r['request']['history'],(120,111,90)):item['value']=value
            r['input_sha256']=canonical_hash(r['request'])
            for key in ('scores','memories'):objects[key][index]['input_sha256']=r['input_sha256']
    manifest=publish_fixture(root,objects)
    if numeric_identity is not None:
        manifest['numeric']=dict(numeric_identity)
        (root/'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest))
    return load_bundle(root)


class NumericCacheTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((ROOT/'timeline_v2/fixed_evidence/cache.py').exists(),'numeric cache implementation missing')
        self.p=importlib.import_module('timeline_v2.fixed_evidence.cache')
        torch.set_num_threads(2)

    def test_cache_matches_real_native_forward_with_complete_multivariate_groups(self):
        with tempfile.TemporaryDirectory() as d:
            bundle=multivariate_fixture(Path(d));e=build_evidence(bundle,['a:1','b:1']);m=model()
            c=self.p.encode_numeric(m,e)
            self.assertEqual(c.hidden.shape,(2,2,3,32));self.assertFalse(c.hidden.requires_grad)
            with torch.no_grad():
                direct=m.backbone(context=e.context.masked_fill(~e.context_mask,float('nan')).flatten(0,1),context_mask=e.context_mask.flatten(0,1),
                    group_ids=e.group_ids.flatten(),num_output_patches=3).quantile_preds
            pred=m.predict_from_cache(self.p.native_cache(c)).quantile_preds
            torch.testing.assert_close(pred,direct,rtol=0,atol=0)
            for i,rid in enumerate(e.record_ids):
                single=self.p.encode_numeric(m,build_evidence(bundle,[rid]))
                local=m.predict_from_cache(self.p.native_cache(single)).quantile_preds
                torch.testing.assert_close(local,pred[i*2:(i+1)*2],rtol=1e-5,atol=1e-5)

    def test_padding_patch_count_and_revision_have_distinct_identity(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);m=model()
            a=self.p.encode_numeric(m,e,padding_length=16)
            padded=self.p.encode_numeric(m,e,padding_length=32)
            longer=self.p.encode_numeric(m,e,num_output_patches=4)
            keys=[self.p.cache_key(**dict(c.identity['key_parts'])) for c in (a,padded,longer)]
            self.assertEqual(len(set(keys)),3)
            pa=m.predict_from_cache(self.p.native_cache(a)).quantile_preds
            pb=m.predict_from_cache(self.p.native_cache(padded)).quantile_preds
            torch.testing.assert_close(pa,pb,rtol=1e-5,atol=1e-5)
            m.fixed_evidence_identity['model_revision']='changed'
            with self.assertRaisesRegex(ValueError,'revision'):self.p.encode_numeric(m,e)

    def test_group_identity_changes_key_and_partial_or_merged_groups_are_rejected(self):
        parts=dict(evidence_identity={'input':'x'},model_identity={'revision':'r'},dtype='torch.float32')
        self.assertNotEqual(self.p.cache_key(**parts,group_identity=[[0,0],[1,1]]),
                            self.p.cache_key(**parts,group_identity=[[0,1],[0,1]]))
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1','b:1']);m=model()
            for groups in (torch.tensor([[0,1],[2,2]]),torch.zeros((2,2),dtype=torch.long)):
                with self.assertRaisesRegex(ValueError,'group'):self.p.encode_numeric(m,replace(e,group_ids=groups))
            with self.assertRaisesRegex(ValueError,'variable|complete'):
                self.p.encode_numeric(m,replace(e,context=e.context[:,:1],context_mask=e.context_mask[:,:1],group_ids=e.group_ids[:,:1]))

    def test_changed_values_mask_weights_and_dtype_cannot_reuse_cache_identity(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);m=model()
            a=self.p.encode_numeric(m,e)
            x=e.context.clone();x[0,1,0]+=2
            c=self.p.encode_numeric(m,replace(e,context=x))
            self.assertNotEqual(a.identity,c.identity)
            mask=e.context_mask.clone();mask[0,1,0]=False
            masked=self.p.encode_numeric(m,replace(e,context_mask=mask))
            self.assertNotEqual(a.identity,masked.identity)
            with torch.no_grad():next(m.backbone.parameters()).add_(.01)
            changed=self.p.encode_numeric(m,e)
            self.assertNotEqual(a.identity,changed.identity)
            base=dict(evidence_identity={},model_identity={},group_identity={})
            self.assertNotEqual(self.p.cache_key(**base,dtype='float32'),self.p.cache_key(**base,dtype='bfloat16'))

    def test_frozen_eval_only_and_invalid_numeric_inputs_fail_before_encoding(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);m=model()
            m.backbone.train()
            with self.assertRaisesRegex(ValueError,'eval'):self.p.encode_numeric(m,e)
            m.backbone.eval();next(m.backbone.parameters()).requires_grad_(True)
            with self.assertRaisesRegex(ValueError,'frozen'):self.p.encode_numeric(m,e)
            m.backbone.requires_grad_(False)
            x=e.context.clone();x[0,0,0]=float('nan')
            with self.assertRaisesRegex(ValueError,'nonfinite'):self.p.encode_numeric(m,replace(e,context=x))
            x=e.context.clone();x[~e.context_mask]=float('nan')
            c=self.p.encode_numeric(m,replace(e,context=x))
            self.assertTrue(torch.isfinite(c.hidden).all())
            clean=self.p.encode_numeric(m,e)
            torch.testing.assert_close(c.hidden,clean.hidden,rtol=0,atol=0)
            self.assertEqual(c.identity,clean.identity)

    def test_atomic_cache_roundtrip_wrong_identity_and_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);m=model();c=self.p.encode_numeric(m,e)
            path=Path(d)/'numeric'/('cache.pt')
            self.p.save_cache(path,c)
            restored=self.p.load_cache(path,expected_identity=c.identity)
            torch.testing.assert_close(restored.hidden,c.hidden,rtol=0,atol=0)
            self.assertEqual(restored.identity,c.identity)
            with self.assertRaises(FileExistsError):self.p.save_cache(path,c)
            with self.assertRaisesRegex(ValueError,'identity'):self.p.load_cache(path,expected_identity={})
            payload=torch.load(path,weights_only=True);payload['tensors']['hidden'][0,0,0,0]+=1
            torch.save(payload,path)
            with self.assertRaisesRegex(ValueError,'hash'):self.p.load_cache(path,expected_identity=c.identity)

    def test_failed_writer_does_not_publish_partial_cache_or_replace_existing_data(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);c=self.p.encode_numeric(model(),e)
            path=Path(d)/'cache.pt'
            with patch('torch.save',side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError,'disk full'):self.p.save_cache(path,c)
            self.assertFalse(path.exists())
            self.p.save_cache(path,c)
            self.p.load_cache(path,expected_identity=c.identity)

    def test_cache_hit_does_not_rerun_encoder_and_input_change_gets_new_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1']);m=model();folder=Path(d)/'cache'
            self.assertTrue(hasattr(self.p,'get_numeric_cache'),'cache lookup must work before encoding')
            original=self.p.get_numeric_cache(folder,m,e)
            with patch.object(m,'encode_numeric',side_effect=AssertionError('cache hit reencoded')):
                hit=self.p.get_numeric_cache(folder,m,e)
            torch.testing.assert_close(hit.hidden,original.hidden,rtol=0,atol=0)
            changed=e.context.clone();changed[0,1,0]+=2
            different=self.p.get_numeric_cache(folder,m,replace(e,context=changed))
            self.assertNotEqual(original.identity,different.identity)
            self.assertEqual(len(list(folder.glob('*.pt'))),2)

    def test_wide_native_head_is_identical_for_fresh_cached_and_zero_residual_inputs(self):
        # Wide CPU GEMMs distinguish a sliced encoder view from the dense tensor
        # produced by cache serialization and H + delta. This is a real head,
        # not a mock asserting a preferred storage implementation.
        from chronos.chronos2.config import Chronos2CoreConfig
        from chronos.chronos2.model import Chronos2Model
        from timeline_v2.fixed_evidence.model import FixedEvidenceForecaster
        from timeline_v2.fixed_evidence.readout import ordered_quantiles
        cfg=backbone().config.to_dict()
        cfg.update(d_model=768,d_ff=3072,d_kv=64,num_heads=12,num_layers=1)
        levels=[.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99]
        cfg['chronos_config']['quantiles']=levels
        torch.set_num_threads(4)
        torch.manual_seed(401)
        m=Chronos2PatchTextFusion(Chronos2Model(Chronos2CoreConfig(**cfg)).eval(),
                                text_dim=4,width=8,heads=2)
        m.fixed_evidence_identity=dict(model_revision='chronos-fixed',adapter_revision='native',postprocess_revision='identity')
        with tempfile.TemporaryDirectory() as d:
            b=multivariate_fixture(Path(d));e=build_evidence(b,['a:1','b:1'])
            cold=self.p.get_numeric_cache(Path(d)/'cache',m,e)
            hot=self.p.get_numeric_cache(Path(d)/'cache',m,e)
            first=m.predict_from_cache(self.p.native_cache(cold)).quantile_preds
            second=m.predict_from_cache(self.p.native_cache(hot)).quantile_preds
            torch.testing.assert_close(first,second,rtol=0,atol=0)
            full=FixedEvidenceForecaster(m,dict(arm='FULL',text_dim=4,width=8,heads=2,u_dim=4))
            expected=ordered_quantiles(first.reshape(2,2,21,48)[...,[0,8,40]],levels)
            torch.testing.assert_close(full(e,cold).quantiles,expected,rtol=0,atol=0)
            torch.testing.assert_close(full(e,hot).quantiles,expected,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
