"""Resolve portable paths, immutable input identities and effective token budgets."""
import copy, hashlib, importlib.metadata as md, json, os, re
from pathlib import Path
from common import HERE, sha, FEATURES

PACKAGES = ['torch','transformers','accelerate','datasets','huggingface_hub','tree-sitter',
            'tree-sitter-go','tree-sitter-java','tree-sitter-python','tree-sitter-ruby','tree-sitter-rust',
            'scikit-learn','numpy','pandas','pyarrow','scipy','threadpoolctl','joblib','tqdm','psutil']


def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def local_identity(path):
    """Content hash local inputs, not merely their mount path or modification date."""
    path=Path(path).resolve(strict=True)
    fs=sorted(p for p in path.rglob('*') if p.is_file() and '.git' not in p.relative_to(path).parts and '.cache' not in p.relative_to(path).parts) if path.is_dir() else [path]
    if not fs: raise ValueError(f'No files in {path}')
    return sha(json.dumps([(str(p.relative_to(path)) if path.is_dir() else path.name,p.stat().st_size,file_sha(p)) for p in fs]))


def code_hash(names):
    return sha(json.dumps([(n,file_sha(HERE/n)) for n in names]))


def resolve_revision(repo,revision,kind,online):
    if re.fullmatch(r'[0-9a-f]{40}',revision or ''): return revision
    if not online: raise ValueError(f'Offline {kind} {repo}: provide a local path or immutable cached commit SHA')
    from huggingface_hub import HfApi
    api=HfApi(); info=(api.model_info if kind=='model' else api.dataset_info)(repo,revision=revision or 'main')
    return info.sha


def configure_environment(c):
    root=Path(c['output_root']).expanduser().resolve()
    for value in [c.get('dataset_id')]+[m.get('id') for m in c['models'].values()]:
        if value and Path(value).expanduser().is_dir():
            inp=Path(value).expanduser().resolve()
            if root==inp or inp in root.parents: raise ValueError(f'Output root must not be inside an input directory: {inp}')
    root.mkdir(parents=True,exist_ok=True)
    # A separately mounted HF cache is supported, but default cache remains under the passed storage root.
    hf=Path(c.get('hf_cache') or root/'hf_cache').expanduser().resolve();hf.mkdir(parents=True,exist_ok=True)
    c['output_root']=str(root);c['hf_cache']=str(hf)
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[k]=str(c['cpu_threads'])
    os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ['HF_HOME']=str(hf);os.environ['HF_HUB_CACHE']=str(hf/'hub');os.environ['HF_DATASETS_CACHE']=str(hf/'datasets')
    os.environ.pop('TRANSFORMERS_CACHE',None)
    if not c.get('online',False):
        os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
    else:
        os.environ.pop('HF_HUB_OFFLINE',None);os.environ.pop('HF_DATASETS_OFFLINE',None)
    for p in [hf/'hub',hf/'datasets',root/'full'/'cache',root/'full'/'runs',root/'full'/'submissions']:
        p.mkdir(parents=True,exist_ok=True)
    return c


def model_kwargs(spec):
    return {'revision':spec.get('revision'), 'local_files_only':spec.get('local_files_only',True)}


def token_budget(spec, requested):
    """Keep the 4096 cap; lower only for an architecture/tokenizer with a smaller finite context."""
    from transformers import AutoConfig, AutoTokenizer
    kw=model_kwargs(spec)
    config=AutoConfig.from_pretrained(spec['id'],**kw)
    if getattr(config,'is_encoder_decoder',False): raise ValueError('Decoder-only causal LM required')
    tok=AutoTokenizer.from_pretrained(spec['id'],use_fast=True,**kw)
    if not tok.is_fast: raise ValueError(f"{spec['id']}: fast tokenizer with source offset mappings required")
    limits=[int(requested)]
    # Transformers uses very large sentinel values for unbounded tokenizers.
    for val in [getattr(tok,'model_max_length',None)]+[getattr(config,k,None) for k in ('max_position_embeddings','n_positions','n_ctx','max_seq_len','seq_length')]:
        if isinstance(val,int) and not isinstance(val,bool) and 1<val<10**9: limits.append(val)
    limit=min(limits)
    if limit<2: raise ValueError('Effective token budget must be >= 2')
    return limit


def resolve_config(c,smoke):
    from dataset_io import resolve_local_dataset, dataset_files
    cfg=copy.deepcopy(c); cfg['smoke']=bool(smoke)
    cfg['versions']={p:md.version(p) for p in PACKAGES}
    mapping=resolve_local_dataset(cfg)
    if mapping:
        cfg['local_dataset']=mapping
        inputs={str(p):local_identity(p) for p in sorted(set(dataset_files(mapping)))}
        cfg['dataset_identity']=sha(json.dumps({'mapping':mapping,'files':inputs},sort_keys=True));cfg['dataset_revision']=None
    else:
        if not cfg.get('dataset_id'): raise ValueError('Supply --dataset-path or --dataset-manifest')
        if Path(cfg['dataset_id']).is_absolute() or cfg['dataset_id'].startswith(('./','../')): raise FileNotFoundError(cfg['dataset_id'])
        cfg['dataset_revision']=resolve_revision(cfg['dataset_id'],cfg.get('dataset_revision'),'dataset',cfg['online'])
        cfg['dataset_identity']=sha(f"{cfg['dataset_id']}@{cfg['dataset_revision']}")
    for key,spec in cfg['models'].items():
        if not spec.get('id'): raise ValueError(f'Provide --{key}-model or PC_{key.upper()}_MODEL')
        p=Path(spec['id']).expanduser()
        if p.is_dir():
            p=p.resolve();spec['id']=str(p);spec['revision']=None;spec['identity']=local_identity(p);spec['local_files_only']=True
        else:
            if p.is_absolute() or spec['id'].startswith(('./','../')): raise FileNotFoundError(p)
            spec['revision']=resolve_revision(spec['id'],spec.get('revision'),'model',cfg['online'])
            spec['identity']=sha(f"{spec['id']}@{spec['revision']}");spec['local_files_only']=not cfg['online']
        requested=cfg['max_tokens'] if key=='target' else cfg['reference_max_tokens']
        spec['effective_max_tokens']=token_budget(spec,requested)
        print(f"{key}: {spec['id']}; effective token budget {spec['effective_max_tokens']}",flush=True)
    cfg['requested_max_tokens']=cfg['max_tokens'];cfg['max_tokens']=cfg['models']['target']['effective_max_tokens']
    # Downstream PCA/DNN modifications do NOT invalidate the expensive extraction cache.
    cfg['extraction_code_hash']=code_hash(['preprocessing.py','categories.py','reference/analyze.py','inference.py','dataset_io.py','runtime_config.py','common.py'])
    cfg['feature_code_hash']=code_hash(['feature_extraction.py'])
    cfg['implementation_hash']=code_hash(['preprocessing.py','categories.py','reference/analyze.py','inference.py','dataset_io.py','runtime_config.py','common.py','feature_extraction.py','pca_activation.py','classifier.py','run.py'])
    # No training hyperparameters, output paths, device IDs or ablation switches in extraction identity.
    relevant={k:v for k,v in cfg['versions'].items() if k not in ('scikit-learn','scipy','threadpoolctl','joblib','psutil')}
    extract={'dataset':cfg['dataset_identity'],'split':cfg['eval_split'],
             'models':{k:{'identity':v['identity'],'max_tokens':v['effective_max_tokens']} for k,v in cfg['models'].items()},
             'dtype':cfg['dtype'],'shard_size':cfg['shard_size'],'smoke':cfg['smoke'],
             'smoke_per_class':cfg['smoke_per_class'],'smoke_unlabeled_per_language':cfg['smoke_unlabeled_per_language'],
             'code':cfg['extraction_code_hash'],'versions':relevant}
    cfg['extraction_signature']=sha(json.dumps(extract,sort_keys=True))[:24]
    cfg['feature_signature']=sha(json.dumps({'extraction':cfg['extraction_signature'],'code':cfg['feature_code_hash']},sort_keys=True))[:16]
    return cfg
