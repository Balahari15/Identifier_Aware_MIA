"""Construct the original 20 length features and 20 syntax losses.
No classification loss threshold. Eligibility is applied later, on training rows only.
"""
from collections import defaultdict
from bisect import bisect_right
import math
import numpy as np
import pandas as pd
from common import *
from categories import char_to_byte_map
from inference import tasks,complete

def finite(v):return v is not None and np.isfinite(v)

class TokenLoss:
    def __init__(self,text,rec):
        if rec['text_sha256']!=sha(text):raise ValueError('Mismatched visible text')
        bm=char_to_byte_map(text);self.n=bm[-1];self.tokens=[]
        if len(rec['offsets'])!=len(rec['losses']):raise ValueError('Mismatched offsets/losses')
        for o,v in zip(rec['offsets'],rec['losses']):
            a,b=o['start'],o['end']
            if not 0<=a<=b<=len(text):raise ValueError('Invalid token offset')
            if a<b and finite(v):self.tokens.append((bm[a],bm[b],float(v)))
        self.tokens.sort();self.starts=[a for a,b,v in self.tokens];self.ends=[]
        for a,b,v in self.tokens:self.ends.append(max(b,self.ends[-1] if self.ends else 0))
        # Distribute each token's NLL uniformly over its UTF-8 bytes. Overlapping
        # token offsets contribute additively; count each covered byte once.
        delta=np.zeros(self.n+1);coverage=np.zeros(self.n+1,dtype=np.int32)
        for a,b,v in self.tokens:delta[a]+=v/(b-a);delta[b]-=v/(b-a);coverage[a]+=1;coverage[b]-=1
        self.mass=np.r_[0.,np.cumsum(np.cumsum(delta)[:-1])];self.cover=np.r_[0,np.cumsum(np.cumsum(coverage)[:-1]>0)]
    def token_mean(self,a,b):
        hits=[t for t in self.tokens[bisect_right(self.ends,a):bisect_right(self.starts,b-1)] if t[0]<b and t[1]>a]
        if not hits or self.cover[b]-self.cover[a]!=b-a:return np.nan
        return float(np.mean([v for _,_,v in hits]))
    def bytes_loss(self,spans,complete_coverage=False):
        merged=[]
        for a,b in sorted(spans):
            if not 0<=a<=b<=self.n:raise ValueError('Invalid byte span')
            if a==b:continue
            if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
            else:merged.append((a,b))
        covered=sum(int(self.cover[b]-self.cover[a]) for a,b in merged);total=sum(b-a for a,b in merged)
        if not covered or (complete_coverage and covered!=total):return np.nan,covered
        return max(0.,float(sum(self.mass[b]-self.mass[a] for a,b in merged)/covered)),covered

def syntax_row(prep,target):
    groups=defaultdict(list)
    for s in prep['syntax_spans']:
        groups[(s['category'],s['name'])].append((s['start'],target.token_mean(s['start'],s['end'])))
    by=defaultdict(list)
    for (c,n),occ in groups.items():
        occ.sort();v=np.array([v for _,v in occ]);by[c,'first'].append(v[0]);by[c,'mean'].append(np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan)
    out={}
    for c in CATEGORIES:
        for variant in ['first','mean']:
            a=np.array(by[c,variant]);a=np.sort(a[np.isfinite(a)])[::-1];n=len(a)
            out[f'count_{c}_{variant}']=n
            for k in [50,100]:out[f'syntax_{c}_{variant}_{k}']=float(a[:(n*k+99)//100].mean()) if n else np.nan
    return out

def length_row(prep,models):
    spans=prep['length_spans'];records=[]
    for s in spans:
        a,b=s['start'],s['end'];v=[m.bytes_loss([(a,b)],True)[0] for m in models]
        if finite(v[0]):records.append((s['name'],b-a,*v))
    # Stable tie break by identifier spelling. Quartiles share SC2 order for all references.
    records.sort(key=lambda r:(r[2],r[0]));out={}
    for q,idx in enumerate(np.array_split(np.arange(len(records)),4),1):
        r=[records[i] for i in idx];b=np.array([x[1] for x in r],float);weight=b if WEIGHTS[prep['language']]=='linear' else np.ones(len(b));v=np.array([x[2:] for x in r],float).reshape(-1,3)
        for name,val in [('target',v[:,0]),('general_diff',v[:,0]-v[:,1]),('coder_diff',v[:,0]-v[:,2])]:
            good=np.isfinite(val);out[f'length_q{q}_{name}']=float(np.average(val[good],weights=weight[good])) if good.any() else np.nan
    comments=[(s['start'],s['end']) for s in prep['comment_spans']];out['length_has_comments']=float(bool(comments))
    for name,ss in [('comment',comments),('whole',[(0,models[0].n)])]:
        vv=[m.bytes_loss(ss) for m in models];out[f'length_{name}_target']=vv[0][0];out[f'length_{name}_general_diff']=vv[0][0]-vv[1][0];out[f'length_{name}_coder_diff']=vv[0][0]-vv[2][0]
        if name=='comment':out['length_comment_scored_bytes']=vv[0][1]
    return out

def build_features(cfg,cache,report):
    import pyarrow.parquet as pq
    result=[]
    for p,d in tasks(cache,'target'):
        dest=feature_root(cfg,cache)/'raw'/p.parent.parent.name/p.parent.name/p.name
        if not dest.exists():
            rr=pq.read_table(p).to_pylist();others=[]
            for k in ['target','general','coder']:
                d=cache/'extracted'/k/p.parent.parent.name/p.parent.name/p.stem
                if not complete(p,d,k):raise ValueError('Incomplete extraction')
                rs=pq.read_table(d/'losses.parquet').to_pylist();mapping={tuple(r[x] for x in KEY):r for r in rs}
                if len(mapping)!=len(rs) or set(mapping)!={tuple(r[x] for x in KEY) for r in rr}:raise ValueError('Loss/sample alignment failure')
                others.append(mapping)
            rows=[]
            for r in rr:
                key=tuple(r[k] for k in KEY);m=[TokenLoss(r['text'],d[key]) for d in others]
                rows.append({**{k:r[k] for k in KEY},**syntax_row(r,m[0]),**length_row(r,m)})
            frame_write(pd.DataFrame(rows),dest)
        result.append(pd.read_parquet(dest))
    df=pd.concat(result,ignore_index=True);meta=pd.read_parquet(cache/'meta.parquet');check_same(meta,df);df=merge(meta,df)
    for l in LANGUAGES:df[f'language_{l}']=df.language.eq(l).astype(float)
    frame_write(df,feature_root(cfg,cache)/'raw_features.parquet')
    counts=[f'count_{c}_{v}' for c in CATEGORIES for v in ['first','mean']];rows=[]
    for (lang,split),d in df.groupby(['language','split']):
        for col in counts:rows.append({'language':lang,'split':split,'count_feature':col,'zero':int(d[col].eq(0).sum()),'positive':int(d[col].gt(0).sum()),'median_positive':d.loc[d[col].gt(0),col].median()})
    csv_write(pd.DataFrame(rows),report/'scorable_identifier_counts.csv')
    for v in ['first','mean']:
        cols=[f'count_{c}_{v}' for c in CATEGORIES];csv_write(df.loc[df.split.eq('validation') & df[cols].eq(0).all(axis=1),KEY+['membership']],report/f'validation_zero_scorable_{v}.csv')

def eligibility(raw,fit_indices):
    """Median of positive counts, pooled labels, independent by language/category/variant."""
    out=raw.copy();med=[]
    for lang in LANGUAGES:
        fit=raw.iloc[fit_indices];fit=fit[fit.language.eq(lang)];mask=raw.language.eq(lang)
        for c in CATEGORIES:
            for v in ['first','mean']:
                col=f'count_{c}_{v}';positive=fit.loc[fit[col].gt(0),col];tau=float(positive.median()) if len(positive) else np.nan
                eligible=mask & raw[col].gt(0) & raw[col].ge(tau)
                for k in [50,100]:out.loc[mask & ~eligible,f'syntax_{c}_{v}_{k}']=np.nan
                med.append({'language':lang,'category':c,'variant':v,'median_positive':tau,'fit_positive':len(positive),'fit_eligible':int(positive.ge(tau).sum()),'validation_eligible':int((eligible & raw.split.eq('validation')).sum())})
    return out,pd.DataFrame(med)
