"""Load complete validation, preserve target token IDs, parse and recover spans.
Syntax: original full-source AST leaf categories, clipped to exact visible span.
Length: original lexical-first identifier extractor on model-visible text.
Recovery adds exact mapped spans only, never changes model input.
"""
import re, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from common import *
from categories import _leaf_label, char_to_byte_map
from reference.analyze import load_parsers, IDENTIFIER_NODE_TYPES, Sample, analyze_model_input, iter_lexical_identifiers

def tokenizer(spec):
    from transformers import AutoTokenizer
    from runtime_config import model_kwargs
    t=AutoTokenizer.from_pretrained(spec['id'],use_fast=True,**model_kwargs(spec))
    if not t.is_fast: raise ValueError('Fast tokenizer with offsets required')
    t.truncation_side='right';return t

def encode(tok,text,limit):
    e=tok(text,add_special_tokens=False,truncation=True,max_length=limit,return_offsets_mapping=True)
    ids=list(map(int,e['input_ids'])); offsets=[(int(a),int(b)) for a,b in e['offset_mapping']]
    if len(ids)!=len(offsets) or any(not 0<=a<=b<=len(text) for a,b in offsets): raise ValueError('Invalid offsets')
    return ids,offsets

def inspect(source,lang,parser):
    buf=source.encode('utf8'); root=parser.parse(buf).root_node
    stack=[root];nodes=[];comments=[];errors=0;named=0
    while stack:
        n=stack.pop();errors+=int(n.type=='ERROR' or n.is_missing);named+=int(n.is_named and n.end_byte>n.start_byte)
        if 'comment' in n.type:
            if n.end_byte>n.start_byte: comments.append((n.start_byte,n.end_byte))
            continue
        if n.child_count: stack.extend(reversed(n.children));continue
        if n.is_named and n.type in IDENTIFIER_NODE_TYPES[lang] and n.end_byte>n.start_byte:
            c=_leaf_label(n,buf,lang)
            if c in CATEGORIES: nodes.append((n.start_byte,n.end_byte,c))
    return sorted(nodes),sorted(comments),('partial' if root.has_error else 'success'),errors,named

def uncomment_with_map(buf,spans,lang):
    """One layer of AST-confirmed comments. Map every retained byte to original."""
    out=bytearray();mapping=[];pos=0
    def keep(a,b):out.extend(buf[a:b]);mapping.extend(range(a,b))
    for a,b in spans:
        if a<pos:continue
        keep(pos,a);body=buf[a:b]
        if lang in ['Go','Java','Rust'] and body.startswith(b'//'):
            start=a+2;tail=buf[start:b]
            if tail.startswith(b'!') or (tail.startswith(b'/') and not tail.startswith(b'//')):start+=1
            if buf[start:b].startswith(b' '):start+=1
            keep(start,b)
        elif lang in ['Go','Java','Rust'] and body.startswith(b'/*') and body.endswith(b'*/'):
            start,end=a+2,b-2;cursor=start
            for m in re.finditer(rb'(?m)^([ \t]*)\* (?=\S)',buf[start:end]):
                cut=start+m.start()+len(m.group(1));keep(cursor,cut);cursor=start+m.end()
            keep(cursor,end)
        elif lang in ['Python','Ruby'] and body.startswith(b'#'):
            start=a+1
            if buf[start:b].startswith(b' '):start+=1
            keep(start,b)
        elif lang=='Ruby' and body.startswith(b'=begin') and re.search(rb'(?m)^=end\b',body):
            first=body.find(b'\n');last=list(re.finditer(rb'(?m)^=end\b',body))[-1].start()
            if first>=0:keep(a+first+1,a+last)
        else:keep(a,b)
        pos=b
    keep(pos,len(buf));return out.decode('utf8'),mapping

def parse_recover(source,lang,parser):
    parse_started=time.perf_counter()
    try: before,comments,status,errors,named=inspect(source,lang,parser);reason=''
    except Exception as e:before,comments,status,errors,named=[],[],'failed',0,0;reason=str(e)
    source_bytes=source.encode('utf8')
    log={'parse_status':status,'error_nodes':errors,'named_nodes':named,'parse_reason':reason,'before_occurrences':len(before),'before_unique':len({(source_bytes[a:b],c) for a,b,c in before})}
    log['parse_seconds']=time.perf_counter()-parse_started
    recovery_started=time.perf_counter()
    after=before; recovery={'attempted':not before,'recovery_status':'not_needed' if before else 'no_ast_comment_spans','recovery_parse_status':'not_attempted','recovery_reason':'','recovered_occurrences':0}
    if not before and comments:
        try:
            buf=source.encode('utf8'); changed,mapping=uncomment_with_map(buf,comments,lang)
            candidates,_,rs,_,_=inspect(changed,lang,parser); cb=changed.encode('utf8');mapped=[]
            for a,b,c in candidates:
                p=mapping[a:b]
                if p and p[-1]-p[0]+1==len(p) and buf[p[0]:p[-1]+1]==cb[a:b]:mapped.append((p[0],p[-1]+1,c))
            after=sorted(set(mapped)); recovery.update(recovery_status='recovered' if after else 'no_recovered_identifiers',recovery_parse_status=rs,recovered_occurrences=len(after))
        except Exception as e:recovery.update(recovery_status='failed',recovery_reason=str(e))
    recovery.update(before_occurrences=len(before),before_unique=log['before_unique'],after_occurrences=len(after),after_unique=len({(source_bytes[a:b],c) for a,b,c in after}),**{f'recovered_{c}':sum(x[2]==c for x in after) if not before else 0 for c in CATEGORIES})
    recovery['recovery_seconds']=time.perf_counter()-recovery_started if not before else 0.0
    recovery['recovered_spans']=[{'identifier':source_bytes[a:b].decode('utf8'),'category':c,'start_byte':a,'end_byte':b} for a,b,c in after] if not before else []
    return after,log,recovery

def prepare_row(row,tok,parser,cfg):
    src=row['content'];lang=row['language'];ids,off=encode(tok,src,cfg['max_tokens']);active=[(a,b) for a,b in off if a<b];lo=min((a for a,b in active),default=0);hi=max((b for a,b in active),default=0)
    text=src[lo:hi];bm=char_to_byte_map(src);start,end=bm[lo],bm[hi];buf=src.encode('utf8')
    nodes,log,rec=parse_recover(src,lang,parser)
    retained=[{'name':buf[a:b].decode('utf8'),'category':c,'start':a-start,'end':b-start} for a,b,c in nodes if start<=a<b<=end]
    for c in CATEGORIES: log[f'retained_{c}']=sum(r['category']==c for r in retained)
    log.update(retained_occurrences=len(retained),retained_unique=len({(r['name'],r['category']) for r in retained}),before_retained_occurrences=len(retained) if not rec['attempted'] else 0,before_retained_unique=len({(r['name'],r['category']) for r in retained}) if not rec['attempted'] else 0)
    rec['recovered_retained_occurrences']=len(retained) if rec['recovery_status']=='recovered' else 0
    # Keep the existing length-MIA lexical-first definition; include recovered AST-validated names when recovery succeeded.
    length_started=time.perf_counter();tb=char_to_byte_map(text);length_spans=[];length_error=''
    try:
        rr=analyze_model_input(Sample(row['sample_id'],lang,row['membership'],text,row['split']),text,parser)
        length_spans=[{'name':r['identifier'],'start':tb[r['first_occurrence_start']],'end':tb[r['first_occurrence_end']]} for r in rr]
    except Exception as e:length_error=str(e)
    if rec['recovery_status']=='recovered':
        known={r['name'] for r in length_spans};wanted={r['name'] for r in retained}-known
        for name,a,b in iter_lexical_identifiers(text,lang):
            if name in wanted:length_spans.append({'name':name,'start':tb[a],'end':tb[b]});wanted.remove(name)
    try: _,comments,_,_,_=inspect(text,lang,parser)
    except Exception as e:comments=[];length_error+='; '+str(e)
    log['length_parse_reason']=length_error;log['length_unique']=len(length_spans);log['length_parse_seconds']=time.perf_counter()-length_started
    key={k:row[k] for k in KEY+['membership']}
    prepared=dict(key,text=text,source_sha256=sha(src),text_sha256=sha(text),token_ids=ids,offsets=[{'start':a-lo,'end':b-lo} for a,b in off],syntax_spans=retained,length_spans=length_spans,comment_spans=[{'start':a,'end':b} for a,b in comments])
    # offsets for empty/special spans outside visible text: normalize empty spans to zero.
    for o in prepared['offsets']:
        if o['start']==o['end']:o['start']=o['end']=0
    return prepared,dict(key,**log),dict(key,**rec)

def load_dataset_rows(cfg,lang,split):
    from dataset_io import rows
    yield from rows(cfg,lang,split)

def prepare(cfg,cache,report,require_cached=False):
    import pyarrow.parquet as pq
    tok=None;parsers=None;all_meta=[];pl=[];rl=[]
    for lang in LANGUAGES:
        for split in ['train','validation']:
            base=cache/'prepared'/lang/split;base.mkdir(parents=True,exist_ok=True);manifest=base/'complete.json'
            if not manifest.exists():
                if require_cached: raise FileNotFoundError(f'No completed preparation: {base}')
                if tok is None: tok=tokenizer(cfg['models']['target']);parsers=load_parsers()
                for p in base.glob('shard-*.parquet'):p.unlink()
                rows=[];parse=[];recovery=[];meta=[];shard=0
                for row in load_dataset_rows(cfg,lang,split):
                    p,a,b=prepare_row(row,tok,parsers[lang],cfg);rows.append(p);parse.append(a);recovery.append(b);meta.append({k:row[k] for k in KEY+['membership']})
                    if len(rows)>=cfg['shard_size']:frame_write(pd.DataFrame(rows),base/f'shard-{shard:06d}.parquet');rows=[];shard+=1
                if rows:frame_write(pd.DataFrame(rows),base/f'shard-{shard:06d}.parquet');shard+=1
                frame_write(pd.DataFrame(meta),base/'meta.parquet');frame_write(pd.DataFrame(parse),base/'parse.parquet');frame_write(pd.DataFrame(recovery),base/'recovery.parquet');json_write({'rows':len(meta),'shards':shard},manifest)
            info=read_json(manifest);shards=sorted(base.glob('shard-*.parquet'));m=pd.read_parquet(base/'meta.parquet');keys(m)
            if len(shards)!=info['shards'] or len(m)!=info['rows'] or sum(pq.ParquetFile(p).metadata.num_rows for p in shards)!=len(m):raise ValueError(f'Corrupt preparation: {base}')
            pp=pd.read_parquet(base/'parse.parquet');rr=pd.read_parquet(base/'recovery.parquet');check_same(m,pp);check_same(m,rr)
            all_meta.append(m);pl.append(pp);rl.append(rr);print('Prepared',lang,split,len(m),flush=True)
    meta=pd.concat(all_meta,ignore_index=True);keys(meta)
    if not cfg['smoke'] and cfg.get('expected_validation_rows') is not None and meta.split.eq('validation').sum()!=cfg['expected_validation_rows']:raise ValueError('Unexpected validation count')
    frame_write(meta,cache/'meta.parquet')
    p=pd.concat(pl,ignore_index=True);r=pd.concat(rl,ignore_index=True)
    frame_write(p,report/'ast_parsing_log.parquet');frame_write(r,report/'identifier_recovery_log.parquet')
    csv_write(p.assign(zero=p.before_occurrences.eq(0),retained_zero=p.retained_occurrences.eq(0)).groupby(['language','split','parse_status'],dropna=False).agg(samples=('sample_id','size'),zero_identifiers=('zero','sum'),retained_zero_after_recovery=('retained_zero','sum'),before_occurrences=('before_occurrences','sum'),retained_before_recovery=('before_retained_occurrences','sum'),retained_after_recovery=('retained_occurrences','sum'),parse_seconds=('parse_seconds','sum'),length_parse_seconds=('length_parse_seconds','sum')).reset_index(),report/'ast_parsing_summary.csv')
    csv_write(r.assign(recovered=r.recovery_status.eq('recovered')).groupby(['language','split','recovery_status']).agg(samples=('sample_id','size'),attempted=('attempted','sum'),recovered_samples=('recovered','sum'),recovered_occurrences=('recovered_occurrences','sum'),recovered_retained=('recovered_retained_occurrences','sum'),recovery_seconds=('recovery_seconds','sum'),**{f'recovered_{c}':(f'recovered_{c}','sum') for c in CATEGORIES}).reset_index(),report/'identifier_recovery_summary.csv')
    csv_write(p.loc[p.split.eq('validation') & p.retained_occurrences.eq(0),KEY+['membership','parse_status']],report/'validation_zero_identifiers.csv')
