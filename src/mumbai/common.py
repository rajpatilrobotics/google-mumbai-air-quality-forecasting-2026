from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import sys
import numpy as np
import pandas as pd

TZ = 'Asia/Kolkata'
HOUR = pd.Timedelta(hours=1)
KEY = ['location_id', 'hour_end']
STATIONS = {
    11611: ('Malad West, Mumbai - IITM', 12236426, 'site_5402'),
    11606: ('Borivali East, Mumbai - IITM', 12236418, 'site_5400'),
    3409511: ('Shivaji Nagar, Mumbai - BMC', 12238576, 'site_5961'),
    3409510: ('Byculla, Mumbai - BMC', 12238567, 'site_5960'),
}

def stamp(x):
    t = pd.Timestamp(x)
    return t.tz_localize(TZ) if t.tzinfo is None else t.tz_convert(TZ)

def times(x):
    return pd.to_datetime(x, utc=True).dt.tz_convert(TZ)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + '\n')

def environment():
    names = ['numpy', 'pandas', 'catboost', 'scikit-learn', 'pyarrow', 'torch', 'chronos-forecasting', 'transformers']
    versions = {}
    for name in names:
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    import os
    return {'python': sys.version, 'platform': platform.platform(), 'processor':platform.processor(), 'logical_cpu_count':os.cpu_count(), 'packages': versions}

def finite_prediction(values):
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all(): raise ValueError('Non-finite predictions; inspect missing inputs/model output.')
    return np.maximum(a, 0)

def code_hash(root):
    return digest({str(p.relative_to(root)): sha(p) for p in sorted((Path(root)/'src').rglob('*.py'))})


def save_code_snapshot(root,destination):
    import zipfile
    destination=Path(destination)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((Path(root)/'src').rglob('*.py')):z.write(p,p.relative_to(root))
    return sha(destination)


def resource_usage():
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor=1024**2 if sys.platform=='darwin' else 1024
    return {'process_peak_rss_mb':value/divisor,'scope':'Lifetime process peak, not an isolated per-fold measurement'}
