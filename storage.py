"""Conservative disk guard. Never silently delete or substitute features."""
import shutil
from pathlib import Path
from resources import size_bytes


def check_storage(cfg,additional_bytes=0):
    root=Path(cfg['output_root']);max_bytes=int(cfg.get('storage_limit_gb',200)*10**9)
    used=size_bytes(root)
    # Include separately configured writable HF cache once (when outside storage root).
    hf=Path(cfg.get('hf_cache',root/'hf_cache'))
    if hf != root and root not in hf.parents: used+=size_bytes(hf)
    free=shutil.disk_usage(root).free
    if used+additional_bytes>max_bytes or free<additional_bytes:
        raise RuntimeError(f'Storage budget: used {used/1e9:.2f} GB, additional {additional_bytes/1e9:.2f} GB, limit {max_bytes/1e9:.2f} GB, filesystem free {free/1e9:.2f} GB. No cache deleted; increase available storage only within competition limits.')
    return used
