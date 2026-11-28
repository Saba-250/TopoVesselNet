import json, random, os, hashlib
from pathlib import Path
import numpy as np
import torch, yaml

ROOT=Path(__file__).resolve().parents[1]
def config(path=None, overrides=None):
    with open(ROOT/'configs/default.yaml') as f: c=yaml.safe_load(f)
    if path:
        with open(path) as f: c.update(yaml.safe_load(f) or {})
    if overrides: c.update(overrides)
    return c

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)

def device_of(s='auto'):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if s=='auto' else torch.device(s)

def json_save(obj,p):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=True))

def atomic_save(obj,p):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp'); torch.save(obj,tmp); os.replace(tmp,p)

def load_checkpoint(p,device='cpu'):
    return torch.load(p,map_location=device,weights_only=False)

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def batch_to(b,dev):
    return {k:v.to(dev,non_blocking=True) if torch.is_tensor(v) else v for k,v in b.items()}
