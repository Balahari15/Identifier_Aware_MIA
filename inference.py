"""One forward pass per target sample supplies NLL and whole-sequence activations.
Checkpoint ownership is by immutable prepared shard, independent of GPU count.
"""
import argparse, os, time, subprocess, sys, gc
from pathlib import Path
import numpy as np
import pandas as pd
from common import *
from preprocessing import tokenizer,encode

def atomic_npy(a,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with open(tmp,'wb') as f:np.save(f,a,allow_pickle=False)
    os.replace(tmp,p)

def forward(model,ids,device,hidden):
    import torch
    if not ids:return [],None
    x=torch.tensor([ids],device=device,dtype=torch.long)
    with torch.inference_mode():
        out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,output_hidden_states=hidden,return_dict=True)
        z=out.logits[0]; losses=[None]
        for a in range(0,len(ids)-1,32):
            b=min(a+32,len(ids)-1);losses.extend(torch.nn.functional.cross_entropy(z[a:b].float(),x[0,a+1:b+1],reduction='none').cpu().tolist())
        if not np.isfinite(losses[1:]).all():raise ValueError('Nonfinite target NLL')
        h=None
        if hidden:
            if not out.hidden_states or len(out.hidden_states)<2:raise ValueError('Model does not expose transformer hidden states')
            # Index 0 is embedding output, not a transformer layer.
            h=np.stack([torch.cat([v[0].float().mean(0),v[0].float().std(0,unbiased=False)]).cpu().numpy() for v in out.hidden_states[1:]])
            if not np.isfinite(h).all():raise ValueError('Nonfinite hidden activation')
        return losses,h

def tasks(cache,model_key):
    res=[]
    for p in sorted((cache/'prepared').glob('*/*/shard-*.parquet')):
        dest=cache/'extracted'/model_key/p.parent.parent.name/p.parent.name/p.stem
        res.append((p,dest))
    return res

def complete(p,dest,key):
    marker=dest/'complete.json'
    if not marker.exists():return False
    m=read_json(marker)
    if not (dest/'losses.parquet').exists() or (key=='target' and not (dest/'hidden.npy').exists()):raise ValueError(f'Incomplete committed shard: {dest}')
    if m['prepared_sha256']!=file_hash(p):raise ValueError(f'Prepared shard changed: {p}')
    return True

def file_hash(path):
    import hashlib
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def worker(cfg,cache,key,jobs,stats):
    import torch,pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM
    spec=cfg['models'][key];device='cuda:0'; tok=tokenizer(spec)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic();n=0;tokens=0;new=0;shape=None
    from runtime_config import model_kwargs
    model=AutoModelForCausalLM.from_pretrained(spec['id'],**model_kwargs(spec),torch_dtype=getattr(torch,cfg['dtype']),low_cpu_mem_usage=True).to(device).eval()
    maxpos=getattr(model.config,'max_position_embeddings',None);limit=spec.get('effective_max_tokens',cfg['max_tokens'] if key=='target' else cfg['reference_max_tokens'])
    if isinstance(maxpos,int) and maxpos<limit:raise ValueError(f'{key} max_position_embeddings={maxpos} < configured token budget {limit}')
    if key=='target':
        # Determine actual layer and feature dimensions without relying on architecture constants.
        dummy=tok.encode('x',add_special_tokens=False)[:1]
        if not dummy:raise ValueError('Tokenizer cannot encode a one-token probe')
        _,probe=forward(model,dummy,device,True);shape=probe.shape
        from storage import check_storage
        pending_rows=sum(pq.ParquetFile(pp).metadata.num_rows for pp,dd in jobs if not complete(Path(pp),Path(dd),key))
        projected_hidden_bytes=int(pending_rows*np.prod(shape)*4)
        print(f'Pending target hidden summaries: {projected_hidden_bytes/1e9:.2f} GB (excludes losses and other artifacts)',flush=True)
        check_storage(cfg,projected_hidden_bytes)
    for pp,dd in jobs:
        p,dest=Path(pp),Path(dd)
        if complete(p,dest,key):continue
        rr=pq.read_table(p).to_pylist();out=[];hs=[]
        for r in rr:
            text=r['text'];ids=r['token_ids'];offsets=r['offsets']
            if key!='target':ids,off=encode(tok,text,limit);offsets=[{'start':a,'end':b} for a,b in off]
            losses,h=forward(model,ids,device,key=='target')
            if len(losses)!=len(ids) or len(offsets)!=len(ids):raise ValueError('Loss alignment failure')
            if key=='target':
                if h is None:h=np.full(shape,np.nan,dtype=np.float32)
                if h.shape!=shape:raise ValueError('Hidden shape changed within model')
                hs.append(h.astype(np.float32,copy=False))
            out.append({**{k:r[k] for k in KEY},'text_sha256':r['text_sha256'],'token_ids':ids,'offsets':offsets,'losses':losses});n+=1;tokens+=len(ids)
        frame_write(pd.DataFrame(out),dest/'losses.parquet')
        if key=='target':atomic_npy(np.stack(hs,axis=1),dest/'hidden.npy') # [layers, samples, 2*hidden]
        json_write({'prepared_sha256':file_hash(p),'rows':len(rr),'hidden_shape':list(shape) if shape else None},dest/'complete.json');new+=1
        print(key,dest.parent.parent.name,dest.parent.name,dest.name,len(rr),flush=True)
        if new%32==0:
            from storage import check_storage
            check_storage(cfg)
    elapsed=time.monotonic()-start
    json_write({'model':key,'gpu':os.environ.get('CUDA_VISIBLE_DEVICES','logical cuda:0'),'seconds':elapsed,'samples':n,'tokens':tokens,'new_shards':new,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20},stats)
    del model;gc.collect();torch.cuda.empty_cache()

def available_gpus(cfg,force=False):
    """DelftBlue allocates one GPU. Do not select or remap a physical GPU index/UUID."""
    import torch
    return [0] if torch.cuda.is_available() and torch.cuda.device_count()>=1 else []

def extract(cfg,cache,report,key,force=False):
    all_jobs=tasks(cache,key);pending=[(str(p),str(d)) for p,d in all_jobs if not complete(p,d,key)]
    pending_paths={p for p,d in pending};resumed_samples=sum(read_json(d/'complete.json')['rows'] for p,d in all_jobs if str(p) not in pending_paths)
    info={'model':key,'total_shards':len(all_jobs),'resumed_shards':len(all_jobs)-len(pending),'new_shards':len(pending),'resumed_samples':resumed_samples}
    if not pending:info['new_samples']=0;json_write(info,report/f'{key}_cache.json');print(key,'all cached',flush=True);return
    gpus=available_gpus(cfg,force)[:len(pending)]
    if not gpus:raise RuntimeError('No CUDA GPU visible. Run in an allocated GPU job or set CUDA_VISIBLE_DEVICES externally.')
    procs=[];logs=[]
    try:
        for j,gpu in enumerate(gpus):
            job=report/f'{key}_gpu{gpu}_jobs.json';json_write(pending[j::len(gpus)],job)
            env=dict(os.environ,TOKENIZERS_PARALLELISM='false');env['OMP_NUM_THREADS']=str(cfg['cpu_threads'])
            log=open(report/f'{key}_gpu{gpu}.log','w');logs.append(log)
            p=subprocess.Popen([sys.executable,str(HERE/'inference.py'),'--config',str(cache/'config.json'),'--cache',str(cache),'--key',key,'--jobs',str(job),'--stats',str(report/f'{key}_gpu{gpu}_stats.json')],env=env,stdout=log,stderr=subprocess.STDOUT);procs.append(p)
        print(f'{key}: {len(pending)} pending shards; worker log(s): {report}/{key}_gpu*.log',flush=True)
        last_progress=time.monotonic()
        while any(p.poll() is None for p in procs):
            if time.monotonic()-last_progress>=30:
                done=sum((Path(d)/'complete.json').exists() for _,d in pending)
                print(f'{key}: {done}/{len(pending)} new shards committed',flush=True);last_progress=time.monotonic()
            if any(p.poll() not in (0,None) for p in procs):raise RuntimeError(f'{key} worker failed; inspect {report}/*gpu*.log')
            time.sleep(2)
        if any(p.returncode for p in procs):raise RuntimeError(f'{key} worker failed; inspect worker logs')
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:p.wait()
        for l in logs:l.close()
    if not all(complete(p,d,key) for p,d in all_jobs):raise ValueError('Extraction coverage incomplete')
    info['new_samples']=sum(read_json(Path(d)/'complete.json')['rows'] for _,d in pending)
    json_write(info,report/f'{key}_cache.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--cache',required=True);p.add_argument('--key',required=True);p.add_argument('--jobs',required=True);p.add_argument('--stats',required=True);a=p.parse_args();worker(read_json(a.config),Path(a.cache),a.key,read_json(a.jobs),a.stats)
