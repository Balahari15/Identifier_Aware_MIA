"""Explicit data adapters. Preserve source order and all evaluation rows.
No inference of labels from IDs, filenames, or held-out data.
"""
from pathlib import Path
import json
from common import LANGUAGES, LABELS


def resolve_local_dataset(cfg):
    """Return canonical split mapping for a local dataset or manifest.

    Manifest: {"Go": {"train": ["...parquet"], "validation": [...]}, ...}.
    Local layout: ROOT/<language>/<split>[-...].{parquet,csv,jsonl,json},
    or ROOT/<language> (a datasets.DatasetDict saved with save_to_disk).
    """
    manifest = cfg.get('dataset_manifest')
    root = Path(cfg['dataset_id']).expanduser() if cfg.get('dataset_id') else None
    if manifest:
        mp = Path(manifest).expanduser().resolve(strict=True)
        mapping = json.loads(mp.read_text()); base = mp.parent
    elif root is not None and root.is_dir():
        root = root.resolve(); mapping = {}; base = root
        for lang in LANGUAGES:
            ld = root/lang
            if not ld.is_dir():
                raise ValueError(f'Missing language directory {ld}; supply --dataset-manifest for other layouts')
            mapping[lang] = {}
            for split in ('train', cfg['eval_split']):
                sd = ld/split
                if (sd/'state.json').is_file():
                    mapping[lang][split] = {'saved_dataset': str(sd)}
                else:
                    fs = []
                    for ext in ('parquet','csv','jsonl','json'):
                        fs.extend(ld.glob(f'{split}.{ext}'))
                        fs.extend(ld.glob(f'{split}-*.{ext}'))
                        if sd.is_dir(): fs.extend(sd.glob(f'*.{ext}'))
                    if not fs:
                        raise ValueError(f'No data for {lang}/{split} in {ld}; supply --dataset-manifest')
                    mapping[lang][split] = [str(p) for p in sorted(set(fs))]
    else:
        return None
    out = {}
    def absolute(p):
        p = Path(p).expanduser()
        return str((p if p.is_absolute() else base/p).resolve(strict=True))
    for lang in LANGUAGES:
        out[lang] = {}
        for split in ('train', 'validation'):
            source = 'train' if split == 'train' else cfg['eval_split']
            try: spec = mapping[lang][source]
            except KeyError as e: raise ValueError(f'Dataset manifest missing {lang}/{source}') from e
            if isinstance(spec, dict):
                if set(spec) != {'saved_dataset'}: raise ValueError('Expected saved_dataset entry')
                p = absolute(spec['saved_dataset'])
                if not (Path(p)/'state.json').is_file(): raise ValueError(f'Not a saved Dataset: {p}')
                out[lang][split] = {'saved_dataset': p}
            else:
                files = [absolute(p) for p in ([spec] if isinstance(spec,str) else spec)]
                if not files or any(not Path(p).is_file() for p in files): raise ValueError(f'Invalid files for {lang}/{source}')
                suffixes = {Path(p).suffix.lower() for p in files}
                if suffixes <= {'.json','.jsonl'}: fmt = 'json'
                elif suffixes == {'.parquet'}: fmt = 'parquet'
                elif suffixes == {'.csv'}: fmt = 'csv'
                else: raise ValueError(f'Mixed/unsupported data formats for {lang}/{source}: {suffixes}')
                out[lang][split] = {'format':fmt,'files':files}
    return out


def dataset_files(mapping):
    for lang in LANGUAGES:
        for split in ('train','validation'):
            spec = mapping[lang][split]
            if 'saved_dataset' in spec: yield Path(spec['saved_dataset'])
            else:
                for p in spec['files']: yield Path(p)


def load_split(cfg, lang, split):
    from datasets import load_dataset, load_from_disk, DownloadConfig
    if cfg.get('local_dataset'):
        spec = cfg['local_dataset'][lang][split]
        if 'saved_dataset' in spec: return load_from_disk(spec['saved_dataset'])
        kw = {}
        # Preserve numeric-looking identifiers in CSVs, including leading zeroes.
        if spec['format'] == 'csv': kw['dtype'] = {'sample_id':str, 'content':str, 'membership':str}
        return load_dataset(spec['format'], data_files={'train':spec['files']}, split='train', **kw)
    actual = 'train' if split == 'train' else cfg.get('eval_split','validation')
    return load_dataset(cfg['dataset_id'],lang,split=actual,revision=cfg['dataset_revision'],
                        download_config=DownloadConfig(local_files_only=not cfg.get('online',False)))


def rows(cfg, lang, split):
    ds=load_split(cfg,lang,split)
    required={'sample_id','content'} | ({'membership'} if split=='train' else set())
    if not required.issubset(ds.column_names): raise ValueError(f'{lang}/{split}: required columns {required}, got {ds.column_names}')
    labels_=list(ds['membership']) if 'membership' in ds.column_names else [None]*len(ds)
    # Only training labels are used for fitting. Keep ALL evaluation samples.
    indices=[i for i,l in enumerate(labels_) if split=='validation' or l in LABELS]
    if cfg['smoke']:
        indices=[]
        for l in LABELS: indices.extend([i for i,x in enumerate(labels_) if x==l][:cfg['smoke_per_class']])
        if split=='validation': indices.extend([i for i,x in enumerate(labels_) if x not in LABELS][:cfg['smoke_unlabeled_per_language']])
        indices.sort()
    if split=='train' and not cfg['smoke'] and len(indices)!=len(ds):
        print(f'{lang}: excluded {len(ds)-len(indices)} training rows without known membership labels',flush=True)
    if not indices: raise ValueError(f'No usable rows in {lang}/{split}')
    for i in indices:
        r=ds[i]; sid=r['sample_id']; text=r['content']
        if sid is None or not str(sid).strip() or not isinstance(text,str): raise ValueError(f'Invalid row {lang}/{split}/{i}')
        yield dict(sample_id=str(sid),language=lang,split=split,membership=labels_[i] if labels_[i] in LABELS else None,content=text)
