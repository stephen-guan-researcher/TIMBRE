"""Frozen quantized Qwen3-14B penultimate full-token features for CAF DoubleCast."""
import argparse
import json
from pathlib import Path
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT/'artifacts/chronomem_sota/caf7m_m4_monthly_pilot_20260907')
    p.add_argument('--model',type=Path,default=ROOT/'data/chronomem_sota/doublecast_bundle_20260907/mlx-community__Qwen3-14B-4bit')
    p.add_argument('--rows',default='',help='Comma-separated DEV row indices; default all')
    p.add_argument('--context-mode',choices=['real','none','shuffled'],default='real')
    p.add_argument('--split',choices=['train','val'],default='val')
    p.add_argument('--stop-after-block',type=int,choices=[35,39],default=39)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();records=[];memory=[]
    try:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import KVCache
        from mlx_lm.models.base import create_attention_mask
        cap=9*1024**3;mx.set_memory_limit(cap);mx.set_cache_limit(128*1024**2)
        def sample(stage):
            mx.synchronize()
            m={'stage':stage,'active':mx.get_active_memory(),'cache':mx.get_cache_memory(),'peak':mx.get_peak_memory()}
            memory.append(m)
            if m['active']+m['cache']>cap or m['peak']>cap:raise RuntimeError('9GiB memory cap exceeded')
        with np.load(a.data_dir/'DATA.npz',allow_pickle=False) as z:x=z[f'{a.split}_x'].astype(np.float32)
        texts=json.loads((a.data_dir/'TEXTS.json').read_text())[f'{a.split}_texts']
        metadata=json.loads((a.data_dir/'ROWS.json').read_text())[a.split]
        rows=[int(i) for i in a.rows.split(',')] if a.rows else list(range(len(x)))
        if not rows or len(set(rows))!=len(rows) or min(rows)<0 or max(rows)>=len(x):raise ValueError('invalid rows')
        if len(texts)!=len(x) or len(metadata)!=len(x):raise ValueError('source row mismatch')
        model,tokenizer=load(str(a.model));model.eval()
        if len(model.model.layers)!=40 or model.args.hidden_size!=5120:raise ValueError('Qwen3-14B architecture required')
        sample('loaded')
        if a.context_mode=='shuffled' and len(rows)<2:raise ValueError('shuffled context needs at least two selected rows')
        context_sources={row:(rows[(i+1)%len(rows)] if a.context_mode=='shuffled' else row if a.context_mode=='real' else None) for i,row in enumerate(rows)}
        for row in rows:
            valid=np.isfinite(x[row]);scale=float(np.sum(np.abs(x[row][valid]),dtype=np.float32)/np.float32(np.sum(valid))) if valid.any() else 1.
            if not scale>0:scale=1.
            meta=metadata[row]
            future=meta['future_timestamp'][0]
            source=context_sources[row]
            context=texts[source] if source is not None else ''
            prompt=(f'<info>\nforecast_start_date={future}\nfrequency={meta["freq"]}\n'
                    f'scale_factor={scale:.4f}\n</info>\n\n<context>\n{context}\n</context>')
            # Author pipeline uses raw AutoTokenizer, not a chat template.
            ids=tokenizer.encode(prompt)
            if not ids or len(ids)>model.args.max_position_embeddings:raise ValueError('full prompt exceeds context; no truncation')
            cache=[KVCache() for _ in range(a.stop_after_block)];parts=[]
            for offset in range(0,len(ids),128):
                h=model.model.embed_tokens(mx.array([ids[offset:offset+128]]))
                mask=create_attention_mask(h,cache[0])
                # HF hidden_states[-2] is block38 output, BEFORE block39 and final RMSNorm.
                for layer,c in zip(model.model.layers[:a.stop_after_block],cache):h=layer(h,mask,c)
                mx.eval(h,*[v for c in cache for v in c.state]);sample(f'row{row}:offset{offset}')
                hidden_dtype=str(h.dtype)
                parts.append(np.asarray(h[0].astype(mx.float32)))
                del h,mask
            features=np.concatenate(parts,axis=0)
            if features.shape!=(len(ids),5120) or not np.isfinite(features).all():raise ValueError('invalid full-token features')
            filename=f'features_{row:03d}.npz'
            np.savez_compressed(a.output/filename,embeddings=features,attention_mask=np.ones(len(ids),dtype=np.int64),row_index=np.array(row,dtype=np.int64),hidden_compute_dtype=np.array(hidden_dtype))
            (a.output/f'prompt_{row:03d}.txt').write_text(prompt)
            records.append({'row_index':row,'file':filename,'token_count':len(ids),'scale':scale,'scale_dtype':'float32 history meanabs','forecast_start_date':future,'frequency':meta['freq'],'context_mode':a.context_mode,'context_source_row':source,'split':a.split,'executed_blocks':a.stop_after_block,'hidden_compute_dtype':hidden_dtype})
            (a.output/'PROGRESS.json').write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps(records[-1]),flush=True)
            del cache,parts,features;mx.clear_cache()
        result={'status':'completed','rows':records,'model':str(a.model.resolve()),'hidden_states_index':-2 if a.stop_after_block==39 else None,
                'executed_blocks':a.stop_after_block,'split':a.split,'final_norm':False,'lm_head':False,'pooling':None,'truncated_tokens':0,
                'context_mode':a.context_mode,'context_sources':context_sources,
                'dtype':'float32 output; original MLX4bit model compute','quantized_adaptation':True,
                'memory_cap_bytes':cap,'peak_bytes':max(m['peak'] for m in memory),'elapsed_seconds':time.monotonic()-start}
        (a.output/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
    except BaseException as e:
        (a.output/'FAILURE.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc(),'completed_rows':records},indent=2)+'\n');raise
    finally:(a.output/'MEMORY.json').write_text(json.dumps(memory,indent=2)+'\n')

if __name__=='__main__':main()
