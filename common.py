"""Shared identifiers, atomic output, reproducible configuration."""
from pathlib import Path
import hashlib, json, os, re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LANGUAGES = ['Go','Java','Python','Ruby','Rust']
CATEGORIES = ['function_definition','function_call','variable_name','parameter','other_identifier']
KEY = ['sample_id','language','split']
LABELS = ['member','non-member']
WEIGHTS = {'Go':'linear','Java':'uniform','Python':'uniform','Ruby':'linear','Rust':'linear'}
SYNTAX = [f'syntax_{c}_{v}_{k}' for c in CATEGORIES for v in ['first','mean'] for k in [50,100]]
LENGTH = [f'length_q{q}_{m}' for q in range(1,5) for m in ['target','general_diff','coder_diff']] + ['length_comment_target','length_comment_general_diff','length_comment_coder_diff','length_has_comments','length_comment_scored_bytes','length_whole_target','length_whole_general_diff','length_whole_coder_diff']
ONEHOT = [f'language_{l}' for l in LANGUAGES]
FEATURES = {'syntax_only':SYNTAX+ONEHOT,'length_only':LENGTH+ONEHOT,'syntax_length':SYNTAX+LENGTH+ONEHOT,'syntax_length_pca':SYNTAX+LENGTH+ONEHOT+['pca_score']}

def sha(s): return hashlib.sha256(s.encode('utf8')).hexdigest()
def json_write(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str));os.replace(tmp,path)
def frame_write(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');df.to_parquet(tmp,index=False,compression='zstd');os.replace(tmp,path)
def csv_write(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');df.to_csv(tmp,index=False);os.replace(tmp,path)
def read_json(p): return json.loads(Path(p).read_text())
def keys(df):
    if df.duplicated(KEY).any(): raise ValueError('Duplicate sample keys')
    return set(map(tuple,df[KEY].itertuples(index=False,name=None)))
def check_same(a,b):
    if keys(a)!=keys(b): raise ValueError('Sample coverage mismatch')
def merge(a,b):
    check_same(a,b)
    return a.merge(b,on=KEY,validate='one_to_one',how='left',sort=False)
def cfg_load(path): return read_json(path)
def resolve_config(cfg,smoke):
    from runtime_config import resolve_config as resolve
    return resolve(cfg,smoke)

def cache_path(cfg):
    mode='smoke' if cfg['smoke'] else 'full'; root=Path(cfg['output_root']).resolve()/mode
    return root,root/'cache'/cfg['extraction_signature']

def feature_root(cfg,cache):
    # Default retained for unit tests and external callers using the original API.
    return cache/'features'/cfg['feature_signature'] if cfg.get('feature_signature') else cache/'features'

def labels(df): return df.membership.eq('member').astype(int).to_numpy()
