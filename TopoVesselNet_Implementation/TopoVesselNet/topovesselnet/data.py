"""Data discovery, fixed split manifests, aligned preprocessing, and synthetic test data."""
import re, warnings, json
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.model_selection import KFold
from .utils import json_save, sha256

DOMAINS=['DRIVE','STARE','CHASE_DB1']
EXT={'.png','.jpg','.jpeg','.tif','.tiff','.gif','.ppm','.bmp'}
def read_rgb(p):
    with Image.open(p) as im: return np.asarray(im.convert('RGB')).copy()
def read_mask(p):
    with Image.open(p) as im:
        a=np.asarray(im.convert('RGB'))
    # Reject colored artery-vein labels, not binary vessel labels.
    if np.any(a[:,:,0]!=a[:,:,1]) or np.any(a[:,:,1]!=a[:,:,2]): raise ValueError(f'Non-grayscale mask: {p}. Supply original binary vessel annotation.')
    a=a[:,:,0]; return (a>0 if a.max()<=1 else a>=128).astype(np.uint8)
def derive_fov(rgb):
    g=rgb.max(2); binary=g>max(5, int(np.percentile(g,95)*.025));
    binary=ndi.binary_closing(binary,iterations=3); lab,n=ndi.label(binary)
    if n:
        counts=np.bincount(lab.ravel());counts[0]=0;binary=lab==counts.argmax()
    binary=ndi.binary_fill_holes(binary)
    if binary.mean()<.2: raise ValueError('Derived FOV too small; supply explicit FOV mask')
    return binary.astype(np.uint8)

def discover(root):
    root=Path(root).resolve(); rows=[]
    for domain in DOMAINS:
        dr=root/domain
        if not dr.exists(): continue
        fs=sorted(p for p in dr.rglob('*') if p.suffix.lower() in EXT and p.is_file())
        def rel(p):return str(p.relative_to(dr)).lower()
        if domain=='DRIVE':
            for p in fs:
                m=re.match(r'(\d{2})_(training|test|train)$',p.stem,re.I)
                if not m or 'mask' in rel(p) or 'manual' in rel(p):continue
                i=m[1]; cand=[q for q in fs if re.match(i+r'_manual1$',q.stem,re.I)]
                if not cand: raise FileNotFoundError(f'DRIVE image {i}: first observer mask missing. Official test labels may need separate authorized acquisition; use manifest CSV.')
                fov=[q for q in fs if q.stem.startswith(i+'_') and 'mask' in rel(q) and 'manual' not in rel(q)]
                second=[q for q in fs if re.match(i+r'_manual2$',q.stem,re.I)]
                rows.append([domain,i,i,str(p),str(cand[0]),str(fov[0]) if fov else '',str(second[0]) if second else ''])
        elif domain=='STARE':
            for p in fs:
                if not re.fullmatch(r'im\d{4}',p.stem,re.I):continue
                ident=p.stem.lower(); first=[q for q in fs if q.name.lower().startswith(ident+'.ah.') or (q.stem.lower()==ident and 'ah' in str(q.parent).lower())]
                second=[q for q in fs if q.name.lower().startswith(ident+'.vk.') or (q.stem.lower()==ident and 'vk' in str(q.parent).lower())]
                if not first:continue
                if p in first or p in second:continue
                rows.append([domain,ident,ident,str(p),str(first[0]),'',str(second[0]) if second else ''])
        else:
            for p in fs:
                m=re.fullmatch(r'Image_(\d{2})([LR])',p.stem,re.I)
                if not m:continue
                ident=p.stem; first=[q for q in fs if q.stem.lower() in [ident.lower()+'_1stho',ident.lower()+'_1st',ident.lower()+'_1']]
                second=[q for q in fs if q.stem.lower() in [ident.lower()+'_2ndho',ident.lower()+'_2nd',ident.lower()+'_2']]
                if not first: raise FileNotFoundError(f'CHASE_DB1 {ident}: first observer mask missing')
                rows.append([domain,ident,m[1],str(p),str(first[0]),'',str(second[0]) if second else ''])
    return pd.DataFrame(rows,columns=['dataset','image_id','subject_id','image','mask','fov','mask2'])

def prepare_manifest(root,out,manifest=None,strict=True):
    df=pd.read_csv(manifest,dtype=str,keep_default_na=False) if manifest else discover(root)
    for col in ['fov','mask2']:
        if col not in df:df[col]=''
    for col in ['dataset','image_id','subject_id','image','mask']:
        if col not in df:raise ValueError(f'Missing column {col}')
    if df.empty:raise ValueError('No data found. See README for layout or use custom CSV.')
    if df.duplicated(['dataset','image_id']).any():raise ValueError('Duplicate image IDs')
    if not set(df.dataset)<=set(DOMAINS):raise ValueError('Unknown dataset names')
    if (df[['image_id','subject_id','image','mask']]=='').any().any():raise ValueError('Empty required manifest field')
    base=Path(manifest).resolve().parent if manifest else Path(root).resolve()
    for col in ['image','mask','fov','mask2']:
        df[col]=df[col].map(lambda x:str((base/Path(x)).resolve()) if x else '')
    if strict:
        for d,n in zip(DOMAINS,[40,20,28]):
            if (df.dataset==d).sum()!=n:raise ValueError(f'{d}: expected {n} images, got {(df.dataset==d).sum()}')
        ch=df[df.dataset=='CHASE_DB1']; assert len(ch.subject_id.unique())==14 and (ch.groupby('subject_id').size()==2).all(),'CHASE requires 14 subjects with 2 eyes each'
        ids={int(x) for x in df[df.dataset=='DRIVE'].image_id};assert ids==set(range(1,41)), 'DRIVE IDs must be 1–40'
    hashes=[]
    for r in df.itertuples():
        rgb=read_rgb(r.image); y=read_mask(r.mask); f=read_mask(r.fov) if r.fov else derive_fov(rgb)
        if rgb.shape[:2]!=y.shape or y.shape!=f.shape:raise ValueError(f'Shape mismatch {r.image_id}')
        if not (y*f).any():raise ValueError(f'Empty vessel mask {r.image_id}')
        if r.mask2 and read_mask(r.mask2).shape!=y.shape:raise ValueError('Observer-2 shape mismatch')
        hashes.append(sha256(r.image))
    if len(set(hashes))!=len(hashes):raise ValueError('Duplicate fundus image content detected')
    df['image_sha256']=hashes; df['mask_sha256']=[sha256(p) for p in df['mask']]; df['fov_sha256']=[sha256(p) if p else '' for p in df.fov]; out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(out,index=False);return df

def read_manifest(p):return pd.read_csv(p,dtype=str,keep_default_na=False)

def split(df,mode='within',target='DRIVE',fold=0,fold_seed=2026,source=None):
    rng=np.random.default_rng(fold_seed)
    def within(d,fold):
        x=df[df.dataset==d].sort_values('image_id')
        if d=='DRIVE':
            ids=x.image_id.astype(int);return x[ids.between(21,36)],x[ids.between(37,40)],x[ids.between(1,20)]
        groups=np.array(sorted(x.subject_id.unique())); folds=list(KFold(5,shuffle=True,random_state=fold_seed).split(groups)); tr,te=folds[fold]
        pool=groups[tr]; val=np.random.default_rng(fold_seed+fold).permutation(pool)[:3 if d=='STARE' else 2]
        return x[x.subject_id.isin(pool)&~x.subject_id.isin(val)],x[x.subject_id.isin(val)],x[x.subject_id.isin(groups[te])]
    if mode=='within':a,b,c=within(target,fold)
    elif mode in ('transfer','lodo'):
        sources=['DRIVE'] if mode=='transfer' else [d for d in DOMAINS if d!=target];a=[];b=[]
        for d in sources:
            if d=='DRIVE':tr,va,_=within(d,0) # official test never used as source
            else:
                x=df[df.dataset==d];groups=np.array(sorted(x.subject_id.unique())); vg=rng.permutation(groups)[:3 if d=='STARE' else 2];tr=x[~x.subject_id.isin(vg)];va=x[x.subject_id.isin(vg)]
            a.append(tr);b.append(va)
        a,b=pd.concat(a),pd.concat(b);c=df[df.dataset==target]
        if target=='DRIVE':c=c[c.image_id.astype(int)<=20] # official benchmark test only
    else:raise ValueError(mode)
    for x in (a,b,c):
        if x.empty:raise ValueError(f'Empty split {mode}/{target}/{fold}')
    sets=[set(zip(x.dataset,x.subject_id)) for x in (a,b,c)]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]),'Subject leakage'
    return [x.reset_index(drop=True) for x in (a,b,c)]

def letterbox(a,size,mask=False):
    h,w=a.shape[:2];s=min(size/h,size/w);nh,nw=max(1,round(h*s)),max(1,round(w*s));top,left=(size-nh)//2,(size-nw)//2
    z=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_NEAREST if mask else (cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)); out=np.zeros((size,size)+a.shape[2:],dtype=a.dtype);out[top:top+nh,left:left+nw]=z
    return out,(h,w,top,left,nh,nw)
def restore(a,meta,mask=False):
    h,w,t,l,nh,nw=map(int,meta);return cv2.resize(a[t:t+nh,l:l+nw],(w,h),interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR)

def structural(y):
    y=y.astype(bool);s=skeletonize(y); neigh=ndi.convolve(s.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant')-s
    b=ndi.binary_dilation(y,np.ones((3,3)))^ndi.binary_erosion(y,np.ones((3,3)))
    return b.astype('float32'),s.astype('float32'),(s&(neigh==1)).astype('float32'),(s&(neigh>=3)).astype('float32')

def corrupt(rgb,kind=None,severity=1,rng=None):
    if not kind:return rgb
    rng=rng or np.random.default_rng(0);i=severity-1;x=rgb.astype('float32')/255
    if kind=='noise':x+=rng.normal(0,[.02,.04,.08][i],x.shape)
    elif kind=='blur':x=cv2.GaussianBlur(x,(0,0),[.7,1.4,2.1][i])
    elif kind=='gamma':x=x**[1.2,1.5,1.8][i]
    elif kind=='contrast':x=(x-.5)*[.85,.65,.45][i]+.5
    elif kind=='illumination':x*=1+np.linspace(-[.15,.3,.45][i],[.15,.3,.45][i],x.shape[1])[None,:,None]
    elif kind=='jpeg':
        ok,z=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,[70,40,15][i]]);return cv2.cvtColor(cv2.imdecode(z,1),cv2.COLOR_BGR2RGB)
    else:raise ValueError(kind)
    return (np.clip(x,0,1)*255).astype(np.uint8)

def appearance(rgb,rng):
    x=(rgb.astype('float32')/255)**rng.uniform(.8,1.2);x=(x-.5)*rng.uniform(.85,1.15)+.5+rng.uniform(-.08,.08)
    if rng.random()<.3:x+=rng.normal(0,.015,x.shape)
    if rng.random()<.2:x=cv2.GaussianBlur(x,(3,3),.6)
    return (np.clip(x,0,1)*255).astype(np.uint8)

def transform(rgb,y,fov,rng):
    n=rgb.shape[0];m=cv2.getRotationMatrix2D(((n-1)/2,(n-1)/2),rng.uniform(-20,20),rng.uniform(.9,1.1))
    if rng.random()<.5:m[0,:]*=-1;m[0,2]+=n-1
    if rng.random()<.5:m[1,:]*=-1;m[1,2]+=n-1
    def warp(x,method):return cv2.warpAffine(x,m,(n,n),flags=method,borderMode=cv2.BORDER_CONSTANT)
    return warp(rgb,cv2.INTER_LINEAR),warp(y,cv2.INTER_NEAREST),warp(fov,cv2.INTER_NEAREST),m.astype('float32')

def preprocess(rgb,fov,c):
    x=rgb.astype('float32')/255*fov[...,None];corr=x-cv2.GaussianBlur(x,(0,0),c['illumination_sigma']);mask=fov.astype(bool)
    valid=corr[mask];z=(corr-valid.mean(0))/(valid.std(0)+1e-6);z*=fov[...,None]
    g=corr[:,:,1];lo,hi=g[mask].min(),g[mask].max();g=(np.clip((g-lo)/(hi-lo+1e-6),0,1)*255).astype(np.uint8)
    g=cv2.createCLAHE(c['clahe_clip'],(c['clahe_grid'],)*2).apply(g).astype('float32')/255*fov
    return z.transpose(2,0,1).astype('float32'),g[None].astype('float32')

class Fundus(Dataset):
    def __init__(self,df,c,training=False,two_views=False,corruption=None,domain_ids=None):
        self.df=df.reset_index(drop=True);self.c=c;self.training=training;self.two_views=two_views;self.corruption=corruption;self.domain_ids=domain_ids or {d:i for i,d in enumerate(DOMAINS)}
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i];rgb=read_rgb(r.image);y=read_mask(r['mask']);f=read_mask(r.fov) if r.fov else derive_fov(rgb)
        if self.corruption:rgb=corrupt(rgb,*self.corruption,rng=np.random.default_rng(self.c['seed']+i))
        rgb,meta=letterbox(rgb,self.c['size']);y,_=letterbox(y,self.c['size'],True);f,_=letterbox(f,self.c['size'],True)
        rng=np.random.default_rng(np.random.randint(0,2**32-1)) if self.training else None
        def view():
            a,b,d,m=transform(rgb,y,f,rng) if self.training else (rgb,y,f,np.eye(2,3,dtype='float32'))
            if self.training:a=appearance(a,rng)
            b=b*d;z,g=preprocess(a,d,self.c);bd,sk,ep,bi=structural(b)
            return {'rgb':z,'green':g,'raw':a.transpose(2,0,1).astype('float32')/255,'vessel':b[None].astype('float32'),'fov':d[None].astype('float32'),'boundary':bd[None]*d,'skeleton':sk[None],'endpoint':ep[None],'bifurcation':bi[None],'matrix':m}
        v=view()
        if self.two_views:v.update({k+'2':a for k,a in view().items() if k in ('rgb','green','fov','matrix')})
        v.update(dataset=r.dataset,image_id=r.image_id,subject_id=r.subject_id,meta=np.asarray(meta),domain=self.domain_ids.get(r.dataset,0));return v

class BalancedBatchSampler(Sampler):
    def __init__(self,df,batch,seed):
        self.groups=[np.where(df.dataset.to_numpy()==d)[0] for d in sorted(df.dataset.unique())];self.batch=batch;self.seed=seed;self.epoch=0
        if batch%len(self.groups):raise ValueError('Batch size must divide number of source domains')
        self.per=batch//len(self.groups);self.n=max(int(np.ceil(len(x)/self.per)) for x in self.groups)
    def __len__(self):return self.n
    def __iter__(self):
        rng=np.random.default_rng(self.seed+self.epoch);self.epoch+=1
        groups=[np.concatenate([rng.permutation(g) for _ in range(int(np.ceil(self.n*self.per/len(g))))]) for g in self.groups]
        for i in range(self.n):yield rng.permutation(np.concatenate([g[i*self.per:(i+1)*self.per] for g in groups])).tolist()

def loader(df,c,train=False,two=False,balanced=False,corruption=None,domain_ids=None):
    ds=Fundus(df,c,train,two,corruption,domain_ids);kw=dict(num_workers=c['workers'],pin_memory=torch.cuda.is_available())
    if balanced:return DataLoader(ds,batch_sampler=BalancedBatchSampler(df,c['batch_size'],c['seed']),**kw)
    return DataLoader(ds,batch_size=c['batch_size'] if train else 1,shuffle=train,generator=torch.Generator().manual_seed(c['seed']),**kw)

def synthetic(root,n=40,size=96):
    """Synthetic fixtures ONLY; not research data."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True);rows=[];rng=np.random.default_rng(14)
    for d,count in zip(DOMAINS,[n,20,28]):
        for i in range(count):
            ident=f'{i+1:02}' if d=='DRIVE' else f'{i+1:04}';sub=str(i//2) if d=='CHASE_DB1' else ident;folder=root/d;folder.mkdir(exist_ok=True)
            f=np.zeros((size,size),np.uint8);cv2.circle(f,(size//2,size//2),size//2-3,1,-1);y=np.zeros_like(f)
            for j in range(12):
                a=(size//2+rng.integers(-8,9),size//2+rng.integers(-8,9));b=tuple(rng.integers(5,size-5,2));cv2.line(y,a,b,1,int(rng.integers(1,3)))
            y*=f;rgb=np.clip(np.array([170,110,65])[None,None,:]+rng.normal(0,7,(size,size,3))-y[...,None]*45,0,255).astype(np.uint8)*f[...,None]
            p=folder/f'{ident}_image.png';m=folder/f'{ident}_mask.png';v=folder/f'{ident}_fov.png';Image.fromarray(rgb).save(p);Image.fromarray(y*255).save(m);Image.fromarray(f*255).save(v)
            rows.append([d,ident,sub,str(p.resolve()),str(m.resolve()),str(v.resolve()),''])
    df=pd.DataFrame(rows,columns=['dataset','image_id','subject_id','image','mask','fov','mask2']);p=root/'manifest.csv';df.to_csv(p,index=False);return p
