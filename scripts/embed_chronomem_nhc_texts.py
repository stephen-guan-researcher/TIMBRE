#!/usr/bin/env python3
"""Freeze a pinned local MiniLM encoder over accepted DEV source texts only."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
MODEL_ID='sentence-transformers/all-MiniLM-L6-v2'
REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


def masked_mean(token_embeddings, attention_mask):
    weights=attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    return (token_embeddings*weights).sum(dim=1)/weights.sum(dim=1).clamp(min=1e-9)


def make_token_chunks(content_ids, cls_token_id, sep_token_id, max_length=256, max_content_tokens=16384):
    """No overlap or selection; reject empty/excessive sources instead of truncating."""
    if not content_ids or len(content_ids)>max_content_tokens:
        raise ValueError(f'content length {len(content_ids)} outside 1..{max_content_tokens}; no truncation allowed')
    if max_length<3: raise ValueError('chunk needs two special tokens plus content')
    blocks=[content_ids[i:i+max_length-2] for i in range(0,len(content_ids),max_length-2)]
    return [[cls_token_id,*block,sep_token_id] for block in blocks],[len(block) for block in blocks]


def weighted_chunk_pool(chunk_means, content_counts):
    """Average unnormalized chunk means by content-token count; caller normalizes once."""
    weights=torch.as_tensor(content_counts,dtype=chunk_means.dtype,device=chunk_means.device)
    if len(weights)!=len(chunk_means) or not len(weights) or bool((weights<=0).any()):
        raise ValueError('positive content count required for each chunk')
    return (chunk_means*weights[:,None]).sum(dim=0)/weights.sum()


def _encode_token_chunks(sources,ordered,tokenizer,model):
    embeddings=np.empty((len(ordered),384),dtype=np.float32)
    lengths=[];chunk_counts=[];token_hashes=[];tokenization_hash=hashlib.sha256()
    forward_seconds=0.;official_check=None
    for start in range(0,len(ordered),32):
        keys=ordered[start:start+32]
        full=tokenizer([sources[k] for k in keys],add_special_tokens=False,truncation=False,padding=False,verbose=False)
        features=[];ranges=[];weights=[]
        for key,ids in zip(keys,full['input_ids']):
            chunks,counts=make_token_chunks(ids,tokenizer.cls_token_id,tokenizer.sep_token_id)
            lengths.append(len(ids));chunk_counts.append(len(chunks));begin=len(features)
            source_features=[{'input_ids':chunk,'attention_mask':[1]*len(chunk),'token_type_ids':[0]*len(chunk)} for chunk in chunks]
            digest=hashlib.sha256(json.dumps(source_features,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            token_hashes.append(digest);tokenization_hash.update((key+':'+digest+'\n').encode())
            features.extend(source_features);weights.extend(counts);ranges.append((begin,len(features)))
        chunk_vectors=[]
        for offset in range(0,len(features),32):
            encoded=tokenizer.pad(features[offset:offset+32],padding=True,return_tensors='pt')
            tick=time.perf_counter()
            with torch.no_grad():
                hidden=model(**encoded).last_hidden_state
                pooled=masked_mean(hidden,encoded['attention_mask'])
                if official_check is None:
                    expanded=encoded['attention_mask'].unsqueeze(-1).expand(hidden.size()).float()
                    reference=(hidden*expanded).sum(1)/expanded.sum(1).clamp(min=1e-9)
                    official_check=float((reference-pooled).abs().max())
                    if official_check>1e-6: raise ValueError('official chunk mean pooling differs')
            forward_seconds+=time.perf_counter()-tick
            chunk_vectors.append(pooled)
        combined=torch.cat(chunk_vectors)
        for i,(begin,end) in enumerate(ranges):
            pooled=weighted_chunk_pool(combined[begin:end],weights[begin:end])
            embeddings[start+i]=torch.nn.functional.normalize(pooled,p=2,dim=0).numpy()
        if start%1024==0: print(f'chunk-encoded {min(start+32,len(ordered))}/{len(ordered)} sources',flush=True)
    return embeddings,lengths,token_hashes,tokenization_hash,forward_seconds,official_check,chunk_counts


def assemble_text_batch(rows, embedding_by_sha, history_length=4):
    """Right-align oldest→newest texts; return float32 [B,4,384], mask, age_hours.

    Mask is authoritative: a real current text can have age zero like padding.
    This function accepts only the strict text-row interface, never label arrays.
    """
    values=np.zeros((len(rows),history_length,384),dtype=np.float32)
    mask=np.zeros((len(rows),history_length),dtype=np.float32)
    age=np.zeros_like(mask)
    for i,row in enumerate(rows):
        texts=row['texts']
        if len(texts)>history_length: raise ValueError('too many text sources')
        if len({t['source_body_sha256'] for t in texts})!=len(texts): raise ValueError('duplicate text source')
        for j,source in enumerate(texts,history_length-len(texts)):
            vector=np.asarray(embedding_by_sha[source['source_body_sha256']],dtype=np.float32)
            if vector.shape!=(384,) or not np.isfinite(vector).all(): raise ValueError('invalid embedding')
            if source['age_hours']<0: raise ValueError('future text')
            values[i,j]=vector;mask[i,j]=1;age[i,j]=source['age_hours']
    return values,mask,age


def load_embedding_cache(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(zip(data['source_body_sha256'].tolist(),data['embeddings'].copy()))


def _time(value):
    parsed=datetime.fromisoformat(value.replace('Z','+00:00'))
    if parsed.tzinfo is None: raise ValueError('timezone-naive text publication')
    return parsed


def _load_texts(input_dir,manifest):
    sources={}; rows_by_split={}; keys=set(); storm_splits={}
    for split in ('train','validation'):
        path=input_dir/f'{split}_text.jsonl'
        if sha(path)!=manifest['outputs'][split][path.name]['sha256']: raise ValueError('text package hash mismatch')
        rows=[]
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                if set(row)!={'storm_id','advisory_number','split','origin_issue_time','texts'}: raise ValueError('unexpected text-row fields')
                storm=row['storm_id']; year=int(storm[-4:])
                if row['split']!=split or not (1999<=year<=2018 if split=='train' else 2019<=year<=2021): raise ValueError('non-DEV split/year')
                key=f"{storm}:{row['advisory_number']}"
                if key in keys or storm_splits.get(storm,split)!=split: raise ValueError('duplicate sample or mixed storm split')
                keys.add(key);storm_splits[storm]=split
                if len(row['texts'])>4: raise ValueError('more than four accepted texts')
                origin=_time(row['origin_issue_time']); previous=None; row_hashes=set()
                for item in row['texts']:
                    if set(item)!={'source_body_sha256','issue_time','age_hours','sanitized_rationale_full'}: raise ValueError('unexpected source text fields')
                    issued=_time(item['issue_time']); digest=item['source_body_sha256']; text=item['sanitized_rationale_full']
                    if issued>origin or (previous is not None and issued<previous): raise ValueError('future or unsorted source text')
                    if abs((origin-issued).total_seconds()/3600-item['age_hours'])>1e-6: raise ValueError('age differs from publication time')
                    if digest in row_hashes: raise ValueError('duplicate source in sample')
                    row_hashes.add(digest);previous=issued
                    if digest in sources and sources[digest]!=text: raise ValueError('same body SHA has inconsistent sanitized text')
                    sources[digest]=text
                rows.append(row)
        if len(rows)!=manifest['counts'][split]['accepted']: raise ValueError('accepted denominator mismatch')
        rows_by_split[split]=rows
    return sources,rows_by_split


def build_cache(input_dir=None, receipt_path=None, output_dir=None, pooling_mode="truncate"):
    if pooling_mode not in ("truncate","token_chunks"): raise ValueError("unknown pooling mode")
    from transformers import AutoTokenizer, AutoModel
    import transformers
    started=time.perf_counter()
    input_dir=Path(input_dir or ROOT/'data/chronomem_nhc/model_inputs_20260907')
    receipt_path=Path(receipt_path or ROOT/'research/2026-09-07-sota/MINILM_DOWNLOAD.json')
    default_name='minilm_text_chunks_20260907' if pooling_mode=='token_chunks' else 'minilm_text_cache_20260907'
    output_dir=Path(output_dir or ROOT/'data/chronomem_nhc'/default_name)
    if output_dir.exists(): raise ValueError('refusing to overwrite existing cache')
    receipt=json.loads(receipt_path.read_text())
    if receipt['repo_id']!=MODEL_ID or receipt['revision']!=REVISION: raise ValueError('unexpected model revision')
    snapshot=Path(receipt['snapshot_path'])
    for relative,entry in receipt['files'].items():
        if sha(snapshot/relative)!=entry['sha256']: raise ValueError(f'model file hash mismatch: {relative}')
    pooling=json.loads((snapshot/'1_Pooling/config.json').read_text())
    sentence_config=json.loads((snapshot/'sentence_bert_config.json').read_text())
    if pooling['word_embedding_dimension']!=384 or not pooling['pooling_mode_mean_tokens'] or any(pooling.get(k,False) for k in ('pooling_mode_cls_token','pooling_mode_max_tokens','pooling_mode_mean_sqrt_len_tokens')): raise ValueError('official pooling configuration differs')
    if sentence_config['max_seq_length']!=256: raise ValueError('official max sequence length differs')
    manifest_path=input_dir/'manifest.json';input_manifest=json.loads(manifest_path.read_text())
    sources,rows_by_split=_load_texts(input_dir,input_manifest)
    ordered=sorted(sources);text_sha=[hashlib.sha256(sources[k].encode()).hexdigest() for k in ordered]
    torch.set_num_threads(4);torch.manual_seed(0)
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False).to(device='cpu',dtype=torch.float32)
    model.requires_grad_(False);model.eval()
    if pooling_mode=='token_chunks':
        embeddings,lengths,token_hashes,tokenization_hash,forward_seconds,official_check,chunk_counts=_encode_token_chunks(sources,ordered,tokenizer,model)
        retained_lengths=list(lengths)
    else:
        embeddings=np.empty((len(ordered),384),dtype=np.float32)
        lengths=[];retained_lengths=[];token_hashes=[];tokenization_hash=hashlib.sha256()
        forward_seconds=0.;official_check=None
        for start in range(0,len(ordered),32):
            batch=[sources[k] for k in ordered[start:start+32]]
            full=tokenizer(batch,add_special_tokens=True,truncation=False,padding=False,verbose=False)
            lengths.extend(len(ids) for ids in full['input_ids'])
            encoded=tokenizer(batch,add_special_tokens=True,padding=True,truncation=True,max_length=256,return_tensors='pt')
            retained_lengths.extend(encoded['attention_mask'].sum(dim=1).tolist())
            for i,key in enumerate(ordered[start:start+32]):
                n=int(encoded['attention_mask'][i].sum())
                tokens={name:values[i,:n].tolist() for name,values in encoded.items()}
                digest=hashlib.sha256(json.dumps(tokens,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                token_hashes.append(digest);tokenization_hash.update((key+':'+digest+'\n').encode())
            tick=time.perf_counter()
            with torch.no_grad():
                hidden=model(**encoded).last_hidden_state
                pooled=masked_mean(hidden,encoded['attention_mask'])
                normalized=torch.nn.functional.normalize(pooled,p=2,dim=1)
                if official_check is None:
                    # Independent official model-card formula, using expanded masks.
                    expanded=encoded['attention_mask'].unsqueeze(-1).expand(hidden.size()).float()
                    reference=torch.sum(hidden*expanded,1)/torch.clamp(expanded.sum(1),min=1e-9)
                    reference=torch.nn.functional.normalize(reference,p=2,dim=1)
                    official_check=float((reference-normalized).abs().max())
                    if official_check>1e-6: raise ValueError('official mean-pooling parity failed')
            forward_seconds+=time.perf_counter()-tick
            vectors=normalized.numpy()
            if vectors.shape!=(len(batch),384) or not np.isfinite(vectors).all(): raise ValueError('invalid encoder output')
            embeddings[start:start+len(batch)]=vectors
            if start%1024==0: print(f'encoded {min(start+32,len(ordered))}/{len(ordered)} sources',flush=True)
    norms=np.linalg.norm(embeddings,axis=1)
    if not np.allclose(norms,1,atol=1e-5): raise ValueError('embedding normalization failed')
    output_dir.mkdir(parents=True)
    cache_path=output_dir/'source_embeddings.npz'
    np.savez_compressed(cache_path,source_body_sha256=np.asarray(ordered),sanitized_text_sha256=np.asarray(text_sha),
                        tokenization_sha256=np.asarray(token_hashes),embeddings=embeddings)
    lookup=dict(zip(ordered,embeddings));outputs={cache_path.name:{'sha256':sha(cache_path),'bytes':cache_path.stat().st_size}}
    for split,rows in rows_by_split.items():
        values,mask,age=assemble_text_batch(rows,lookup)
        path=output_dir/f'{split}_text_embeddings.npz'
        np.savez_compressed(path,sample_keys=np.asarray([f"{r['storm_id']}:{r['advisory_number']}" for r in rows]),
                            text_embeddings=values,text_mask=mask,text_age_hours=age)
        outputs[path.name]={'sha256':sha(path),'bytes':path.stat().st_size,'sample_count':len(rows)}
    report={'schema_version':1,'model_id':MODEL_ID,'revision':REVISION,'snapshot_path':str(snapshot),
            'model_receipt_sha256':sha(receipt_path),'input_manifest_sha256':sha(manifest_path),
            'text_input_hashes':{s:sha(input_dir/f'{s}_text.jsonl') for s in rows_by_split},
            'script_sha256':sha(__file__),'unique_source_count':len(ordered),'embedding_dimension':384,
            'settings':{'device':'cpu','threads':4,'batch_size':32,'max_length':256,'dtype':'float32','eval':True,
                        'no_grad':True,'pooling_mode':pooling_mode,
                        'pooling':'chunk attention-mask mean including specials; content-count weighted mean; final L2' if pooling_mode=='token_chunks' else 'attention-mask mean; L2 normalize','alignment':'right-aligned oldest-to-newest; zero padding; mask authoritative'},
            'torch_version':torch.__version__,'transformers_version':transformers.__version__,
            'tokenization_hash':tokenization_hash.hexdigest(),'tokenizer_file_hashes':{k:v['sha256'] for k,v in receipt['files'].items() if 'token' in k or k=='vocab.txt'},
            'truncation':{'units':'content tokens excluding specials' if pooling_mode=='token_chunks' else 'token counts include special tokens',
                          'truncated_sources':0 if pooling_mode=='token_chunks' else sum(n>256 for n in lengths),
                          'total_sources':len(lengths),'original_tokens':sum(lengths),'retained_tokens':sum(retained_lengths),
                          'retained_token_fraction':sum(retained_lengths)/max(sum(lengths),1),'max_original_length':max(lengths,default=0)},
            'official_pooling_max_abs_difference':official_check,'min_embedding_norm':float(norms.min()),'max_embedding_norm':float(norms.max()),
            'encoder_forward_seconds':forward_seconds,'total_seconds':time.perf_counter()-started,'outputs':outputs,
            'scope':'Frozen DEV source text only. No targets or test text read. No semantic generation or training.'}
    if pooling_mode=='token_chunks':
        report['chunking']={'content_tokens_per_chunk':254,'max_content_tokens_per_source':16384,
            'total_chunks':sum(chunk_counts),'multi_chunk_sources':sum(n>1 for n in chunk_counts),
            'max_chunks_per_source':max(chunk_counts),'overlap_tokens':0,'topk_selection':False,
            'added_special_tokens':2*sum(chunk_counts),'content_token_coverage':1.0,
            'limitation':'No cross-chunk attention/context; content-weighted chunk means are not a full-context encoder.'}
    (output_dir/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path);parser.add_argument('--receipt',type=Path);parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--pooling',dest='pooling_mode',choices=['truncate','token_chunks'],default='truncate')
    args=parser.parse_args()
    print(json.dumps(build_cache(args.input_dir,args.receipt,args.output_dir,args.pooling_mode),indent=2))
