"""Competition entry point; all fitted artifacts are generated inside the supplied storage root."""
import argparse, datetime, fcntl, os, shutil, traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(HERE/'config.json'))
    p.add_argument('--output-root','--storage-root',dest='output_root')
    p.add_argument('--hf-cache');p.add_argument('--dataset-path','--dataset-id',dest='dataset_id')
    p.add_argument('--dataset-manifest');p.add_argument('--dataset-revision');p.add_argument('--eval-split')
    for key in ['target','general','coder']:
        p.add_argument(f'--{key}-model');p.add_argument(f'--{key}-revision')
    p.add_argument('--expected-validation-rows',type=int);p.add_argument('--sample-submission');p.add_argument('--score-column')
    p.add_argument('--cpu-threads',type=int);p.add_argument('--online',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--all-ablations',action='store_true');p.add_argument('--preflight',action='store_true')
    p.add_argument('--skip-prepare',action='store_true');p.add_argument('--skip-extract',action='store_true')
    return p


def load_configuration(args):
    import json
    c=json.loads(Path(args.config).read_text())
    for attr,env in [('output_root','PC_STORAGE_ROOT'),('hf_cache','PC_HF_CACHE'),('dataset_id','PC_DATASET_PATH'),('dataset_manifest','PC_DATASET_MANIFEST'),('eval_split','PC_EVAL_SPLIT'),('sample_submission','PC_SAMPLE_SUBMISSION'),('score_column','PC_SCORE_COLUMN')]:
        value=getattr(args,attr,None) or os.environ.get(env)
        if value is not None: c[attr]=value
    for attr in ['dataset_revision','expected_validation_rows','cpu_threads']:
        value=getattr(args,attr,None)
        if value is not None:c[attr]=value
    for key in ['target','general','coder']:
        value=getattr(args,f'{key}_model') or os.environ.get(f'PC_{key.upper()}_MODEL')
        revision=getattr(args,f'{key}_revision') or os.environ.get(f'PC_{key.upper()}_REVISION')
        if value:
            if c['models'][key].get('id')!=value: c['models'][key]['revision']='main'
            c['models'][key]['id']=value
        if revision:c['models'][key]['revision']=revision
    if args.online:c['online']=True
    if not c.get('output_root'):raise ValueError('Provide --storage-root or PC_STORAGE_ROOT')
    if not c['models']['target'].get('id'):raise ValueError('Provide --target-model or PC_TARGET_MODEL; no hidden-model fallback')
    if c['pca_C']!=.1 or c['pca_variance']!=[.8,.9,.95,.99] or c['outer_folds']!=5:
        raise ValueError('Competition method uses C=0.1, variance candidates 80/90/95/99%, five cross-fitting folds')
    if not 1<=int(c['cpu_threads'])<=16:raise ValueError('CPU thread count must be between 1 and 16')
    if hasattr(os,'sched_getaffinity'):c['cpu_threads']=min(c['cpu_threads'],len(os.sched_getaffinity(0)))
    if c['max_tokens']!=4096 or c['reference_max_tokens']!=4096:raise ValueError('The original token cap is 4096; shorter model context is handled automatically')
    if c['eval_split']=='train':raise ValueError('Evaluation split cannot be the training split')
    if c.get('expected_validation_rows') is not None and c['expected_validation_rows']<1:raise ValueError('Expected row count must be positive')
    if c.get('storage_limit_gb',200)>200 or c.get('storage_limit_gb',200)<=0:raise ValueError('Storage budget must be positive and no greater than 200 GB')
    c['classifiers']=['syntax_only','length_only','syntax_length','syntax_length_pca'] if args.all_ablations else ['syntax_length_pca']
    # Set before numerical libraries are imported by common/runtime_config.
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]=str(c['cpu_threads'])
    from runtime_config import configure_environment
    return configure_environment(c)


def inspect_inputs(cfg):
    from dataset_io import load_split
    from common import LANGUAGES,LABELS,KEY
    from reference.analyze import load_parsers
    from storage import check_storage
    import torch
    load_parsers();summary=[]
    for lang in LANGUAGES:
        for split in ['train','validation']:
            ds=load_split(cfg,lang,split);cols=set(ds.column_names)
            if not {'sample_id','content'}.issubset(cols) or (split=='train' and 'membership' not in cols):raise ValueError(f'{lang}/{split}: invalid schema')
            lab=ds['membership'] if 'membership' in cols else [None]*len(ds)
            counts={l:sum(x==l for x in lab) for l in LABELS}
            if split=='train' and min(counts.values())<12:raise ValueError(f'{lang}: insufficient examples of each class for the intended splits')
            if len(ds)==0:raise ValueError(f'{lang}/{split} is empty')
            summary.append({'language':lang,'split':split,'rows':len(ds),**counts,'unlabelled':len(ds)-sum(counts.values())})
    val_rows=sum(x['rows'] for x in summary if x['split']=='validation')
    if cfg.get('expected_validation_rows') is not None and not cfg['smoke'] and val_rows!=cfg['expected_validation_rows']:raise ValueError(f'Expected {cfg["expected_validation_rows"]} evaluation rows, got {val_rows}')
    return {'datasets':summary,'cuda_available':torch.cuda.is_available(),'visible_gpu_count':torch.cuda.device_count(),'storage_used_bytes':check_storage(cfg),'token_limits':{k:m['effective_max_tokens'] for k,m in cfg['models'].items()}}


def atomic_copy(src,dest):
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.name+'.tmp');shutil.copy2(src,tmp);os.replace(tmp,dest)


def publish(cfg,root,cache,run_dir):
    from common import json_write,csv_write
    from submission_io import format_submission
    import pandas as pd
    src=run_dir/'submissions';expected={f'{name}.csv' for name in cfg['classifiers']}
    if {p.name for p in src.glob('*.csv')}!=expected:raise ValueError('Unexpected set of classifier outputs')
    chosen=src/'syntax_length_pca.csv'
    formatted=format_submission(pd.read_csv(chosen,dtype={'sample_id':str,'language':str}),cfg)
    csv_write(formatted,run_dir/'submission.csv')
    # Canonical output is always kept; optional template only affects the final export.
    for filename in sorted(expected):atomic_copy(src/filename,root/'submissions'/filename)
    atomic_copy(run_dir/'submission.csv',root/'submission.csv')
    json_write({'run_id':run_dir.name,'run_dir':str(run_dir),'cache':str(cache),'files':sorted(expected),'submission':str(root/'submission.csv'),'smoke':cfg['smoke'],'target_model':cfg['models']['target'],'effective_max_tokens':cfg['max_tokens']},root/'latest_success.json')


def run_pipeline(c,smoke=False,skip_prepare=False,skip_extract=False,preflight=False):
    """Run original algorithm with externally resolved configuration. Returns successful run directory."""
    from common import resolve_config,cache_path,json_write
    from resources import Monitor
    from storage import check_storage
    root=Path(c['output_root'])/('smoke' if smoke else 'full');root.mkdir(parents=True,exist_ok=True)
    # One writer across smoke/full and shared HF cache inside this storage root.
    with open(Path(c['output_root'])/'.run.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another run is using this storage root')
        run_id=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ');run_dir=root/'runs'/run_id;report=run_dir/'reports';report.mkdir(parents=True)
        monitor=Monitor(report,root/'cache',c);status='failed';cache=None
        try:
            with monitor.stage('configuration'):
                cfg=resolve_config(c,smoke);_,cache=cache_path(cfg);cache.mkdir(parents=True,exist_ok=True)
                for folder in [cache/'prepared',cache/'extracted'/'target',cache/'extracted'/'general',cache/'extracted'/'coder',cache/'features'/cfg['feature_signature'],run_dir/'models',run_dir/'features',run_dir/'submissions',report/'pca_models']:
                    folder.mkdir(parents=True,exist_ok=True)
                json_write(cfg,cache/'config.json');json_write(cfg,run_dir/'config_resolved.json');json_write({'cache':str(cache),'run_id':run_id},run_dir/'provenance.json')
                check_storage(cfg)
            monitor.cache=cache
            if preflight:
                with monitor.stage('preflight'):
                    info=inspect_inputs(cfg);json_write(info,report/'preflight.json');print(info,flush=True)
                status='preflight_success';return run_dir
            import torch
            if not torch.cuda.is_available():raise RuntimeError('No CUDA GPU visible. The competition pipeline requires an allocated GPU.')
            from preprocessing import prepare
            from inference import extract,tasks,complete
            from feature_extraction import build_features
            from pca_activation import build_pca
            from classifier import train_all
            with monitor.stage('preprocessing_ast_recovery'):
                prepare(cfg,cache,report,require_cached=skip_prepare);check_storage(cfg)
                if cfg.get('sample_submission') and not smoke:
                    import pandas as pd
                    from submission_io import format_submission
                    m=pd.read_parquet(cache/'meta.parquet');v=m.loc[m.split.eq('validation'),['sample_id','language']].copy();v['membership_score']=0.5
                    format_submission(v,cfg) # fail early on incompatible template; no predictions written
            for key in ['target','general','coder']:
                with monitor.stage(f'inference_{key}'):
                    jobs=tasks(cache,key)
                    if not jobs:raise RuntimeError('No prepared shards')
                    if skip_extract and not all(complete(p,d,key) for p,d in jobs):raise RuntimeError(f'--skip-extract requires complete {key} cache')
                    extract(cfg,cache,report,key);check_storage(cfg)
            with monitor.stage('feature_construction'):
                build_features(cfg,cache,report);check_storage(cfg)
            with monitor.stage('whole_sequence_pca_logistic'):
                torch.cuda.reset_peak_memory_stats()
                build_pca(cfg,cache,report);torch.cuda.synchronize()
                json_write({'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20},report/'pca_gpu_memory.json');check_storage(cfg)
            with monitor.stage('pooled_dnn_classifiers'):
                train_all(cfg,cache,report,run_dir,device='cpu');check_storage(cfg)
            with monitor.stage('publish_submission'):
                publish(cfg,root,cache,run_dir)
            status='success';print('\nSubmission:',root/'submission.csv','\nReports:',report,flush=True);return run_dir
        except BaseException:
            (report/'failure.txt').write_text(traceback.format_exc());raise
        finally:monitor.finish(status,{'run_id':run_id,'cache_signature':cache.name if cache else None,'smoke':smoke})


def main(argv=None):
    args=args_parser().parse_args(argv);c=load_configuration(args)
    return run_pipeline(c,args.smoke,args.skip_prepare,args.skip_extract,args.preflight)

if __name__=='__main__':main()
