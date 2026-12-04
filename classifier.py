"""Four pooled DNNs. Common stratified holdout, train-only preprocessing, final refit."""
import copy, random, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,roc_curve
from common import *
from feature_extraction import eligibility
from pca_activation import training_split

class Preprocessor:
    def __init__(self,columns):self.columns=columns;self.numeric=[c for c in columns if c not in ONEHOT];self.medians=None;self.scaler=None
    def fit(self,df,indices):
        a=df.iloc[indices][self.numeric].replace([np.inf,-np.inf],np.nan);self.medians=a.median().fillna(0.);self.scaler=StandardScaler().fit(a.fillna(self.medians).to_numpy(float));return self
    def transform(self,df):
        a=df[self.numeric].replace([np.inf,-np.inf],np.nan).fillna(self.medians);z=self.scaler.transform(a.to_numpy(float));out=pd.DataFrame(z,columns=self.numeric,index=df.index)
        for c in self.columns:
            if c in ONEHOT:out[c]=df[c].to_numpy(float)
        x=out[self.columns].to_numpy(np.float32)
        if not np.isfinite(x).all():raise ValueError('Nonfinite DNN feature')
        return x
    def state(self):return {'columns':self.columns,'numeric':self.numeric,'imputation_medians':self.medians.to_dict(),'scaler_mean':self.scaler.mean_.tolist(),'scaler_scale':self.scaler.scale_.tolist()}

def set_seed(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def network(n,drop):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n,32),nn.ReLU(),nn.Dropout(drop),nn.Linear(32,16),nn.ReLU(),nn.Dropout(drop),nn.Linear(16,1))

def predict(model,x,device,batch=2048):
    import torch
    model.eval();out=[]
    with torch.inference_mode():
        for a in range(0,len(x),batch):out.extend(torch.sigmoid(model(torch.as_tensor(x[a:a+batch],device=device)).squeeze(-1)).cpu().numpy())
    return np.asarray(out,float)

def fit_dnn(x,y,fit,hold,cfg,device,epochs=None):
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    h=cfg['dnn'];set_seed(cfg['seed']);model=network(x.shape[1],h['dropout']).to(device);optim=torch.optim.AdamW(model.parameters(),lr=h['lr'],weight_decay=h['weight_decay']);lossfn=torch.nn.BCEWithLogitsLoss();loader=DataLoader(TensorDataset(torch.from_numpy(x[fit]),torch.from_numpy(y[fit].astype(np.float32))),batch_size=h['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(cfg['seed']))
    best=-np.inf;best_epoch=0;bad=0;history=[]
    for epoch in range(1,(epochs or h['max_epochs'])+1):
        model.train();total=0.
        for a,b in loader:
            a,b=a.to(device),b.to(device);optim.zero_grad(set_to_none=True);loss=lossfn(model(a).squeeze(-1),b);loss.backward();optim.step();total+=loss.item()*len(a)
        row={'epoch':epoch,'train_bce':total/len(fit)}
        if hold is not None:
            p=predict(model,x[hold],device);auc=roc_auc_score(y[hold],p);row['holdout_auroc']=float(auc)
            if auc>best+1e-12:best=auc;best_epoch=epoch;bad=0
            else:bad+=1
        history.append(row)
        if hold is not None and bad>=h['patience']:break
    return model,(best_epoch if hold is not None else epochs),history

def metrics(y,p):
    if len(np.unique(y))<2:return dict(auroc=np.nan,tpr_at_fpr_01=np.nan)
    fpr,tpr,_=roc_curve(y,p,drop_intermediate=False);return dict(auroc=float(roc_auc_score(y,p)),tpr_at_fpr_01=float(np.max(tpr[fpr<=.01])))

def validate_submission(sub,expected,cfg):
    if list(sub.columns)!=['sample_id','language','membership_score']:raise ValueError('Bad submission schema')
    if sub.duplicated(['sample_id','language']).any() or sub.sample_id.isna().any():raise ValueError('Duplicate/missing submission identifiers')
    if set(map(tuple,sub[['sample_id','language']].itertuples(index=False,name=None)))!=set(map(tuple,expected[['sample_id','language']].itertuples(index=False,name=None))):raise ValueError('Submission coverage mismatch')
    if len(sub)!=len(expected) or (not cfg['smoke'] and cfg.get('expected_validation_rows') is not None and len(sub)!=cfg['expected_validation_rows']):raise ValueError('Submission count mismatch')
    s=sub.membership_score.to_numpy(float)
    if not np.isfinite(s).all() or ((s<0)|(s>1)).any():raise ValueError('Invalid membership scores')

def train_all(cfg,cache,report,run_dir,device='cpu'):
    import torch
    torch.set_num_threads(cfg['cpu_threads']);raw=pd.read_parquet(feature_root(cfg,cache)/'raw_features.parquet').reset_index(drop=True);pca=pd.read_parquet(report/'pca_scores.parquet');raw=merge(raw,pca).reset_index(drop=True)
    y=labels(raw);dev,hold=training_split(raw,cfg);train=np.sort(np.r_[dev,hold]);val=np.flatnonzero(raw.split.eq('validation'));assert not np.intersect1d(train,val).size
    # Guarantee same holdout as PCA stacking, even if a future loader changes order.
    role=pd.read_parquet(report/'dnn_split.parquet');aligned=merge(raw[KEY],role);assert set(dev)==set(np.flatnonzero(aligned.training_role.eq('development'))) and set(hold)==set(np.flatnonzero(aligned.training_role.eq('epoch_holdout')))
    inner,med_i=eligibility(raw,dev);full,med_f=eligibility(raw,train);csv_write(med_i,report/'eligibility_development.csv');csv_write(med_f,report/'eligibility_train.csv');frame_write(full,run_dir/'features'/'combined_features.parquet')
    results=[];submission_checks=[];all_predictions=[]
    for name in cfg.get('classifiers',list(FEATURES)):
        cols=FEATURES[name]
        start=time.monotonic();print('DNN',name,len(cols),'inputs',flush=True)
        prep=Preprocessor(cols).fit(inner,dev);x=prep.transform(inner);_,epoch,h1=fit_dnn(x,y,dev,hold,cfg,device);del x,prep
        prep=Preprocessor(cols).fit(full,train);x=prep.transform(full);model,_,h2=fit_dnn(x,y,train,None,cfg,device,epochs=epoch);p=predict(model,x[val],device);del x
        dest=run_dir/'models'/name;dest.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'input_dim':len(cols),'dropout':cfg['dnn']['dropout']},dest/'model.pt');json_write(prep.state(),dest/'preprocessing.json');json_write({'selected_epoch':epoch,'seconds':time.monotonic()-start,'device':device},dest/'training.json');csv_write(pd.DataFrame(h1),dest/'epoch_selection.csv');csv_write(pd.DataFrame(h2),dest/'final_training.csv')
        pred=raw.iloc[val][KEY+['membership']].copy();pred['membership_score']=p;pred['classifier']=name;all_predictions.append(pred)
        sub=pred[['sample_id','language','membership_score']].copy();validate_submission(sub,raw.iloc[val],cfg);csv_write(sub,run_dir/'submissions'/f'{name}.csv');submission_checks.append({'file':f'{name}.csv','rows':len(sub),'unique_keys':len(sub),'finite_scores':True,'coverage_complete':True})
        for scope in ['pooled']+LANGUAGES:
            d=pred[pred.membership.isin(LABELS)];d=d if scope=='pooled' else d[d.language.eq(scope)];results.append(dict(classifier=name,scope=scope,inputs=len(cols),selected_epoch=epoch,n_labeled=len(d),n_member=int(d.membership.eq('member').sum()),n_non_member=int(d.membership.eq('non-member').sum()),**metrics(labels(d),d.membership_score.to_numpy(float))))
        del model
    csv_write(pd.DataFrame(results),report/'validation_comparison.csv');csv_write(pd.DataFrame(submission_checks),report/'submission_checks.csv');frame_write(pd.concat(all_predictions,ignore_index=True),report/'validation_predictions.parquet')
    # The auxiliary PCA logistic model's validation score is reported, not submitted as a fifth DNN.
    d=raw.iloc[val];d=d[d.membership.isin(LABELS)];r=[]
    for scope in ['pooled']+LANGUAGES:
        q=d if scope=='pooled' else d[d.language.eq(scope)];r.append(dict(scope=scope,n_labeled=len(q),**metrics(labels(q),q.pca_score.to_numpy(float))))
    csv_write(pd.DataFrame(r),report/'pca_baseline.csv')
