"""Full-document frozen Qwen3 encoding for accepted NHC development sources."""
import hashlib,json,os,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.embed_chronomem_nhc_texts import _load_texts,sha
REVISION='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'

def last_valid_pool(hidden,mask):
    if not bool(mask.any(dim=1).all()):raise ValueError('empty token sequence')
    positions=torch.arange(mask.shape[1],device=mask.device).expand_as(mask)
    last=positions.masked_fill(~mask.bool(),-1).max(dim=1).values
    return hidden[torch.arange(len(hidden),device=hidden.device),last]

def reduce_mrl(values,dimension):
    selected=values[:,:dimension].copy();norm=np.linalg.norm(selected,axis=1,keepdims=True)
    if not np.isfinite(selected).all() or np.any(norm<=0):raise ValueError('invalid embedding')
    return selected/norm

def assemble(rows,lookup,dimension):
    values=np.zeros((len(rows),4,dimension),np.float32);mask=np.zeros((len(rows),4),np.float32);age=np.zeros_like(mask)
    for i,row in enumerate(rows):
        if len(row['texts'])>4:raise ValueError('too many sources')
        for j,item in enumerate(row['texts'],4-len(row['texts'])):
            values[i,j]=lookup[item['source_body_sha256']];mask[i,j]=1;age[i,j]=item['age_hours']
    return values,mask,age

BUCKETS=(128,256,512,768,1024,1280)

def bucket_length(length):
    for boundary in BUCKETS:
        if length<=boundary:return boundary
    raise ValueError('predeclared padding buckets exceeded; no truncation')

def memory():
    return {'current_allocated':torch.mps.current_allocated_memory(),'driver_allocated':torch.mps.driver_allocated_memory(),'recommended_max':torch.mps.recommended_max_memory()}

def run():
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0' or not torch.backends.mps.is_available():raise RuntimeError('explicit MPS without fallback required')
    from transformers import AutoModel,AutoTokenizer
    import transformers,inspect
    torch.set_num_threads(2);torch.manual_seed(17);started=time.perf_counter()
    output=ROOT/'data/chronomem_nhc/qwen3_06b_full_20260907';reduced=ROOT/'data/chronomem_nhc/qwen3_06b_mrl384_20260907'
    if output.exists() or reduced.exists():raise ValueError('refusing overwrite')
    receipt_path=ROOT/'research/2026-09-07-sota/QWEN3_EMBEDDING_DOWNLOAD.json';receipt=json.loads(receipt_path.read_text());snapshot=Path(receipt['snapshot_path'])
    if receipt['revision']!=REVISION:raise ValueError('revision mismatch')
    for name,record in receipt['files'].items():
        if sha(snapshot/name)!=record['sha256']:raise ValueError('model receipt mismatch')
    inputs=ROOT/'data/chronomem_nhc/model_inputs_20260907';input_manifest=inputs/'manifest.json'
    sources,rows=_load_texts(inputs,json.loads(input_manifest.read_text()));ordered=sorted(sources)
    if len(ordered)!=6002:raise ValueError('source denominator mismatch')
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,padding_side='left',trust_remote_code=False)
    features=[];token_hashes=[]
    for key in ordered:
        item=tokenizer(sources[key],truncation=False,padding=False)
        if not 0<len(item['input_ids'])<=32768:raise ValueError('token limit '+key)
        features.append(dict(item));token_hashes.append(hashlib.sha256(json.dumps(dict(item),sort_keys=True,separators=(',',':')).encode()).hexdigest())
    lengths=[len(x['input_ids']) for x in features];execution_order=sorted(range(len(ordered)),key=lambda i:-lengths[i])
    output.mkdir(parents=True);reduced.mkdir(parents=True)
    model=AutoModel.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,attn_implementation='sdpa').eval().requires_grad_(False).to('mps')
    model.config.use_cache=False
    source_paths=[Path(__file__),ROOT/'scripts/embed_chronomem_nhc_texts.py',Path(inspect.getfile(type(model))),receipt_path,input_manifest]
    copies=output/'source_snapshot';copies.mkdir()
    source_hashes={str(p):sha(p) for p in source_paths}
    for i,p in enumerate(source_paths):shutil.copyfile(p,copies/f'{i:02d}_{p.name}')
    def encode(indices,padded_length=None):
        batch=tokenizer.pad([features[i] for i in indices],padding='max_length',max_length=padded_length or bucket_length(max(lengths[i] for i in indices)),return_tensors='pt')
        batch={k:v.to('mps') for k,v in batch.items()}
        with torch.inference_mode():
            hidden=model(**batch,use_cache=False).last_hidden_state
            pooled=last_valid_pool(hidden,batch['attention_mask']).float()
            # Left-padded author example reduces to final token exactly.
            torch.testing.assert_close(pooled,hidden[:,-1].float(),rtol=0,atol=0)
            values=torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy()
        if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-5):raise RuntimeError('invalid encoder values')
        return values
    tick=time.perf_counter();first=encode(execution_order[:1]);torch.mps.synchronize();probe={'status':'passed','longest_tokens':max(lengths),'batch_size':1,'seconds':time.perf_counter()-tick,'memory':memory(),'finite_unit_norm':True}
    (output/'RUNTIME_PROBE.json').write_text(json.dumps(probe,indent=2)+'\n');print(json.dumps(probe),flush=True)
    # Fixed-shape and padding invariance checks before the full cache.
    padding_deltas=[]
    for index in [execution_order[0],execution_order[-1]]:
        a=encode([index],padded_length=lengths[index]);b=encode([index],padded_length=bucket_length(lengths[index]))
        delta=float(np.max(np.abs(a-b)));padding_deltas.append(delta)
        if delta>.005:raise RuntimeError('FP16 padding invariance exceeds .005')
    torch.mps.empty_cache()
    # Measure B2 on repeated bounded shapes spanning the corpus, retaining no outputs.
    probe_memory=[]
    for position in np.linspace(0,len(ordered)-2,100,dtype=int):
        encode(execution_order[position:position+2]);torch.mps.empty_cache();probe_memory.append(memory())
        if probe_memory[-1]['driver_allocated']>9*1024**3:raise RuntimeError('B2 driver allocation exceeds conservative 9GiB gate')
    probe.update(batch_size_production=2,padding_buckets=BUCKETS,padding_invariance_max_abs=padding_deltas,
                 repeated_b2_batches=100,repeated_probe_driver_max=max(x['driver_allocated'] for x in probe_memory))
    (output/'RUNTIME_PROBE.json').write_text(json.dumps(probe,indent=2)+'\n');print(json.dumps(probe),flush=True)
    vectors=np.empty((len(ordered),1024),np.float32);peak=memory();forward_start=time.perf_counter()
    for offset in range(0,len(execution_order),2):
        indices=execution_order[offset:offset+2];vectors[indices]=encode(indices);count=offset+len(indices)
        torch.mps.empty_cache()
        current=memory()
        for k in peak:peak[k]=max(peak[k],current[k])
        if count%100==0:
            print(json.dumps({'encoded_sources':count,'total':len(ordered),'seconds':time.perf_counter()-forward_start,'memory':current}),flush=True)
    tokenization_hash=hashlib.sha256(''.join(k+':'+v+'\n' for k,v in zip(ordered,token_hashes)).encode()).hexdigest()
    for directory,dimension in [(output,1024),(reduced,384)]:
        embeds=reduce_mrl(vectors,dimension);lookup=dict(zip(ordered,embeds));outputs={}
        path=directory/'source_embeddings.npz'
        np.savez_compressed(path,source_body_sha256=np.array(ordered),sanitized_text_sha256=np.array([hashlib.sha256(sources[k].encode()).hexdigest() for k in ordered]),tokenization_sha256=np.array(token_hashes),embeddings=embeds)
        outputs[path.name]={'sha256':sha(path),'bytes':path.stat().st_size}
        for split,sample_rows in rows.items():
            values,mask,age=assemble(sample_rows,lookup,dimension);keys=np.array([f"{r['storm_id']}:{r['advisory_number']}" for r in sample_rows])
            with np.load(ROOT/f'data/chronomem_nhc/minilm_text_chunks_20260907/{split}_text_embeddings.npz',allow_pickle=False) as reference:
                for a,b in [(keys,reference['sample_keys']),(mask,reference['text_mask']),(age,reference['text_age_hours'])]:np.testing.assert_array_equal(a,b)
            if not np.all(values[mask==0]==0):raise ValueError('nonzero padding')
            path=directory/f'{split}_text_embeddings.npz';np.savez_compressed(path,sample_keys=keys,text_embeddings=values,text_mask=mask,text_age_hours=age)
            outputs[path.name]={'sha256':sha(path),'bytes':path.stat().st_size,'sample_count':len(keys)}
        manifest={'model_id':receipt['model'],'revision':REVISION,'model_receipt_sha256':sha(receipt_path),'source_hashes':source_hashes,'input_manifest_sha256':sha(input_manifest),
                  'text_input_hashes':{s:sha(inputs/f'{s}_text.jsonl') for s in rows},'unique_source_count':len(ordered),'embedding_dimension':dimension,'outputs':outputs,
                  'settings':{'device':'mps','dtype':'float16','pooling':'last valid token then float32 L2','MRL':'first384 then L2, predefined' if dimension==384 else 'full1024','batch_size':2,'padding_buckets':BUCKETS,'empty_cache':'after each forward','use_cache':False,'attention':'sdpa','truncation':False,'instructions':False,'fallback':0},
                  'tokens':{'total':sum(lengths),'maximum':max(lengths),'coverage':1.,'truncated_sources':0},'tokenization_hash':tokenization_hash,'model_file_hashes':receipt['files'],
                  'torch_version':torch.__version__,'transformers_version':transformers.__version__,'runtime_probe':probe,'sampled_memory_highwater':peak,'memory_note':'sampled after forwards; not allocator peak',
                  'encoder_seconds':time.perf_counter()-forward_start,'total_seconds':time.perf_counter()-started,'scope':'accepted DEV source-only; no targets/test; no training','min_norm':float(np.linalg.norm(embeds,axis=1).min()),'max_norm':float(np.linalg.norm(embeds,axis=1).max())}
        (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':'completed','outputs':[str(output),str(reduced)],'seconds':time.perf_counter()-started}),flush=True)
if __name__=='__main__':run()
