"""Language-specific fast PCA: single selection holdout and fixed-configuration cross-fitting."""
import hashlib
import json
import common as cm
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from common import *
from inference import tasks,complete

def training_split(meta,cfg):
    ix=np.flatnonzero(meta.split.eq('train') & meta.membership.isin(LABELS)); strata=(meta.language+'|'+meta.membership.fillna('')).iloc[ix]
    dev,hold=train_test_split(ix,test_size=cfg['dnn']['holdout'],stratify=strata,random_state=cfg['seed'])
    return np.sort(dev),np.sort(hold)

def folds(indices,y,n,seed):
    counts=np.bincount(y[indices],minlength=2);k=min(n,int(counts.min()))
    if k<2:raise ValueError('Insufficient training labels for stratified PCA selection')
    return [(indices[a],indices[b]) for a,b in StratifiedKFold(k,shuffle=True,random_state=seed).split(indices,y[indices])]

class LayerStore:
    """Layer-major mmap shards; at most one language/layer in RAM at a time."""
    def __init__(self,cache,meta,lang):
        import pyarrow.parquet as pq
        self.meta=meta;self.lang=lang;self.blocks=[];self.shape=None
        index={tuple(r):i for i,r in enumerate(meta[KEY].itertuples(index=False,name=None))};seen=set()
        for p,d in tasks(cache,'target'):
            if p.parent.parent.name!=lang:continue
            if not complete(p,d,'target'):raise ValueError('Hidden shard incomplete')
            rr=pq.read_table(d/'losses.parquet',columns=KEY).to_pandas();ix=np.array([index[tuple(r)] for r in rr.itertuples(index=False,name=None)],int)
            if len(set(ix))!=len(ix) or seen.intersection(ix):raise ValueError('Duplicate activation rows')
            seen.update(ix);f=d/'hidden.npy';arr=np.load(f,mmap_mode='r',allow_pickle=False)
            if arr.ndim!=3 or arr.shape[1]!=len(ix):raise ValueError('Invalid hidden shard shape')
            shape=(arr.shape[0],arr.shape[2]);del arr
            if self.shape is None:self.shape=shape
            elif self.shape!=shape:raise ValueError('Inconsistent hidden dimensions')
            self.blocks.append((f,ix))
        if seen!=set(range(len(meta))) or self.shape is None:raise ValueError('Activation coverage mismatch')
    def layer(self,i):
        x=np.empty((len(self.meta),self.shape[1]),np.float32)
        for p,ix in self.blocks:
            a=np.load(p,mmap_mode='r',allow_pickle=False);x[ix]=a[i];del a
        return x

class Projection:
    def __init__(self,x,y,fit):
        self.prior=float(y[fit].mean());valid=fit[np.isfinite(x[fit]).all(axis=1)];self.fit=valid;self.scaler=None;self.pca=None
        if len(valid)<2 or np.unique(y[valid]).size<2:return
        self.scaler=StandardScaler();z=self.scaler.fit_transform(x[valid]);
        if not np.any(np.var(z,axis=0)>0):return
        self.pca=PCA(svd_solver='full');self.train_z=self.pca.fit_transform(z);self.cumulative=np.cumsum(np.nan_to_num(self.pca.explained_variance_ratio_,nan=0.))
    def ncomp(self,r):
        if self.pca is None:return 0
        return min(len(self.cumulative),int(np.searchsorted(self.cumulative,r,side='left')+1))
    def transform(self,x,ix):
        valid=np.isfinite(x[ix]).all(axis=1);z=None
        if valid.any() and self.pca is not None:z=self.pca.transform(self.scaler.transform(x[ix[valid]]))
        return valid,z
    def model(self,y,r,C):
        k=self.ncomp(r);lr=None
        if k:
            # lbfgs with the sklearn default L2 penalty; C is fixed at 0.1.
            lr=LogisticRegression(C=C,solver='lbfgs',max_iter=1000,random_state=0);lr.fit(self.train_z[:,:k],y[self.fit])
        return k,lr
    def predict(self,y,r,C,x,ix,transformed=None):
        k,lr=self.model(y,r,C);pred=np.full(len(ix),self.prior,float)
        if lr is not None:
            valid,z=transformed if transformed is not None else self.transform(x,ix)
            if z is not None:pred[valid]=lr.predict_proba(z[:,:k])[:,1]
        return pred,k,lr


class GPUProjection(Projection):
    def __init__(self, x, y, fit):
        import torch
        self.prior = float(y[fit].mean())
        valid = fit[np.isfinite(x[fit]).all(axis=1)]
        self.fit = valid
        self.scaler = None
        self.pca = None
        if len(valid) < 2 or np.unique(y[valid]).size < 2:
            return
        self.scaler = StandardScaler()
        z = self.scaler.fit_transform(x[valid])
        if not np.any(np.var(z, axis=0) > 0):
            return
        # Double precision symmetric eigendecomposition of the smaller Gram matrix.
        # Eigenvalues of the centered Gram matrix are proportional to PCA variance.
        with torch.no_grad():
            a = torch.as_tensor(z, dtype=torch.float64, device='cuda:0')
            mean = a.mean(dim=0)
            a -= mean
            n, d = a.shape
            if n >= d:
                vals, vecs = torch.linalg.eigh(a.T @ a)
            else:
                vals, vecs = torch.linalg.eigh(a @ a.T)
            vals = vals.flip(0).clamp_min(0)
            vecs = vecs.flip(1)
            total = vals.sum()
            if not torch.isfinite(total) or total.item() <= 0:
                return
            cumulative = (vals.cumsum(0) / total).cpu().numpy()
            k = min(len(cumulative), int(np.searchsorted(cumulative, .99, side='left') + 1))
            if n >= d:
                comp = vecs[:, :k].T.contiguous()
            else:
                comp = ((a.T @ vecs[:, :k]) / vals[:k].sqrt()).T.contiguous()
            self.cumulative = cumulative[:k]
            self.train_z = (a @ comp.T).cpu().numpy()
            self.pca = PCATransform(mean.cpu().numpy(), comp.cpu().numpy())

class PCATransform:
    def __init__(self, mean, components):
        self.mean_ = mean
        self.components_ = components
    def transform(self, z):
        return (z - self.mean_) @ self.components_.T


def stratified_selection_split(dev, y, seed):
    fit, test = train_test_split(dev, test_size=.20, stratify=y[dev], random_state=seed)
    return np.sort(fit), np.sort(test)


def build_pca(cfg, cache, report, backend='gpu'):
    import joblib
    import torch
    if backend == 'gpu' and not torch.cuda.is_available():
        raise RuntimeError('GPU PCA requested but CUDA is unavailable. CUDA is required by the default fast PCA backend.')
    projection = GPUProjection if backend == 'gpu' else Projection
    print(f'Fast PCA backend: {backend}; C={cfg["pca_C"]}', flush=True)
    cm.json_write({'method': 'single_selection_holdout_then_fixed_configuration_crossfit',
                   'selection_fraction_of_development': .20, 'backend': backend,
                   'selection_bias': 'OOF rows may have influenced the globally selected configuration; DNN epoch holdout and external validation excluded from selection.',
                   'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                  report/'fast_pca_method.json')
    meta = pd.read_parquet(cache/'meta.parquet').reset_index(drop=True)
    meta['global_index'] = np.arange(len(meta))
    dev_global, hold_global = training_split(meta, cfg)
    split = meta[cm.KEY].copy(); split['training_role'] = 'validation'
    split.loc[dev_global, 'training_role'] = 'development'
    split.loc[hold_global, 'training_role'] = 'epoch_holdout'
    cm.frame_write(split, report/'dnn_split.parquet')
    out = np.full(len(meta), np.nan); search = []; summary = []; cache_stats = []
    C = cfg['pca_C']; rs = cfg['pca_variance']
    # Separate cache namespace: never consume nested-CV results.
    script_hash = cm.sha(json.dumps({'source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'seed':cfg['seed'], 'holdout':cfg['dnn']['holdout'], 'variance':rs, 'C':C, 'folds':cfg['outer_folds'], 'versions':cfg.get('versions',{})},sort_keys=True))[:16]
    search_root = cache / f'pca_search_fast_{backend}_{script_hash}'
    with threadpool_limits(limits=cfg['cpu_threads']):
        for lang in cm.LANGUAGES:
            m = meta[meta.language.eq(lang)].reset_index(drop=True)
            y = cm.labels(m); store = LayerStore(cache, m, lang)
            dev = np.flatnonzero(m.global_index.isin(dev_global))
            hold = np.flatnonzero(m.global_index.isin(hold_global))
            train = np.sort(np.r_[dev, hold]); val = np.flatnonzero(m.split.eq('validation'))
            fit, test = stratified_selection_split(dev, y, cfg['seed'])
            selected = None; best_rank = None; resumed = 0; fresh = 0
            for layer in range(store.shape[0]):
                path = search_root / lang / f'layer-{layer+1:04d}.json'
                if path.exists():
                    rows = cm.read_json(path)
                    if len(rows) != len(rs) or {r['variance_target'] for r in rows} != set(rs) or any(r['layer'] != layer+1 or r['C'] != C for r in rows):
                        raise ValueError(f'Fast PCA cache mismatch: {path}')
                    resumed += 1
                else:
                    x = store.layer(layer)
                    proj = projection(x, y, fit); trans = proj.transform(x, test); rows = []
                    for r in rs:
                        pred, k, _ = proj.predict(y, r, C, x, test, trans)
                        rows.append(dict(context='selection_holdout', layer=layer+1, variance_target=r, C=C,
                                         cv_auroc=float(roc_auc_score(y[test], pred)), cv_auroc_std=0.,
                                         fold_components=str(k), folds=1))
                    del x, proj, trans
                    cm.json_write(rows, path); fresh += 1
                for row in rows:
                    search.append(dict(language=lang, **row))
                    rank = (row['cv_auroc'], -layer, -row['variance_target'])
                    if best_rank is None or rank > best_rank:
                        best_rank = rank; selected = row
                print(f'Fast PCA {lang}: searched layer {layer+1}/{store.shape[0]} (resumed={resumed})', flush=True)
            cache_stats.append(dict(language=lang, resumed_layers=resumed, fresh_layers=fresh))
            cm.csv_write(pd.DataFrame(cache_stats), report/'pca_cache_reuse.csv')
            layer = selected['layer']; r = selected['variance_target']; x = store.layer(layer-1)
            print(f'Fast PCA {lang}: selected layer {layer}, variance {r}, holdout AUC {selected["cv_auroc"]:.4f}', flush=True)
            contexts = [(f'dev_oof_{i}', a, b) for i,(a,b) in enumerate(folds(dev,y,cfg['outer_folds'],cfg['seed']))]
            contexts += [('epoch_holdout',dev,hold),('final_validation',train,val)]
            for name, a, b in contexts:
                proj = projection(x,y,a); pred,k,lr = proj.predict(y,r,C,x,b)
                idx = m.global_index.to_numpy()[b]
                if np.isfinite(out[idx]).any(): raise ValueError('PCA cross-fit prediction overlap')
                out[idx] = pred
                row = dict(selected); row['context'] = name
                summary.append(dict(language=lang, **row, n_components=k,
                    actual_variance=float(proj.cumulative[k-1]) if k else 0.,
                    fit_rows=len(a), scored_rows=len(b), missing_hidden_rows=int((~np.isfinite(x[b]).all(axis=1)).sum())))
                if name == 'final_validation':
                    bundle=dict(layer=layer,variance_target=r,scaler=proj.scaler,
                        pca_mean=proj.pca.mean_ if k else None,
                        components=proj.pca.components_[:k].copy() if k else None,
                        logistic=lr,prior=proj.prior,n_components=k)
                    dest=report/'pca_models'/f'{lang}.joblib';dest.parent.mkdir(parents=True,exist_ok=True)
                    joblib.dump(bundle,dest,compress=3)
                del proj
            del x
            cm.csv_write(pd.DataFrame(summary),report/'pca_configuration.csv')
            cm.csv_write(pd.DataFrame(search),report/'pca_search.csv')
    if backend=='gpu': torch.cuda.empty_cache()
    if not np.isfinite(out).all() or ((out<0)|(out>1)).any(): raise ValueError('Invalid/incomplete PCA predictions')
    scores=meta[cm.KEY].copy();scores['pca_score']=out
    cm.frame_write(scores,report/'pca_scores.parquet')
    return scores

