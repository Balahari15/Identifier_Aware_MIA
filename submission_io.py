"""Canonical existing Kaggle CSV; optionally map to an organiser-supplied template."""
from pathlib import Path
import numpy as np
import pandas as pd


def format_submission(pred,cfg):
    canonical=['sample_id','language','membership_score']
    if list(pred.columns)!=canonical:raise ValueError('Unexpected canonical prediction schema')
    if pred[['sample_id','language']].isna().any().any() or pred.duplicated(['sample_id','language']).any():raise ValueError('Invalid prediction keys')
    scores=pred.membership_score.to_numpy(float)
    if not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any():raise ValueError('Invalid scores')
    col=cfg.get('score_column','membership_score')
    if col in ['sample_id','language']:raise ValueError('Score column conflicts with a key')
    template=cfg.get('sample_submission')
    # Smoke intentionally covers only a subset; never claim it matches a full template.
    if not template or cfg.get('smoke',False):return pred.rename(columns={'membership_score':col})
    t=pd.read_csv(Path(template),dtype=str,keep_default_na=False)
    key=['sample_id','language'] if 'language' in t.columns else ['sample_id']
    if set(t.columns)!=set(key+[col]):raise ValueError(f'Template columns {list(t.columns)} do not match {key+[col]}; supply the exact --score-column or use canonical output')
    if t.duplicated(key).any() or pred.duplicated(key).any():raise ValueError('Template/prediction keys are not unique')
    if len(t)!=len(pred):raise ValueError('Template and predictions have different row counts')
    p=pred[key+['membership_score']].rename(columns={'membership_score':col})
    joined=t[key].merge(p,on=key,how='left',sort=False,validate='one_to_one',indicator=True)
    if not joined['_merge'].eq('both').all():raise ValueError('Template and predictions have different keys')
    return joined[list(t.columns)]
