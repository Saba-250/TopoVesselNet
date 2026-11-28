"""Monte-Carlo dropout, crop selection, frozen training caches, and one-time blending."""
import numpy as np, torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset
from .model import RefinementUNet

@torch.no_grad()
def mc_predict(model,b,c,passes=None):
    model.enable_mc();s=[];bd=[];sk=[]
    for _ in range(passes or c['mc_passes']):
        o=model(b['rgb'],b['green'],True);s.append(o['vessel'].float().sigmoid());
        if o['boundary'] is not None:bd.append(o['boundary'].float().sigmoid())
        if o['skeleton'] is not None:sk.append(o['skeleton'].float().sigmoid())
    model.eval();p=torch.stack(s);mean=p.mean(0);var=p.var(0,unbiased=False);m=b['fov'].bool();u=torch.zeros_like(var)
    for i in range(len(mean)):
        a=var[i][m[i]]
        if a.numel():u[i][m[i]]=(a-a.min())/(a.max()-a.min()).clamp_min(1e-12)
    return {'mean':mean*m,'variance':var*m,'uncertainty':u,'boundary':(torch.stack(bd).mean(0) if bd else torch.zeros_like(mean))*m,'skeleton':(torch.stack(sk).mean(0) if sk else torch.zeros_like(mean))*m}

def boxes_and_mask(u,f,c,raw=None,threshold=None):
    k=c['crop_size'];thr=c['uncertainty_threshold'] if threshold is None else threshold;h,w=u.shape
    hard=((raw>thr) if raw is not None else (u>thr))&f.astype(bool);d=ndi.binary_dilation(hard,np.ones((3,3)))&f.astype(bool);lab,n=ndi.label(d,np.ones((3,3)));kept=np.zeros_like(d);boxes=[]
    for i in range(1,n+1):
        ys,xs=np.where(lab==i)
        if len(ys)<c['min_component']:continue
        kept[ys,xs]=True
        # One centroid window; tile large connected components to avoid omitted uncertain pixels.
        def at(y,x):return (max(0,min(h-k,int(round(y-k/2)))),max(0,min(w-k,int(round(x-k/2)))))
        boxes.append(at(ys.mean(),xs.mean()))
        if np.ptp(ys)>=k or np.ptp(xs)>=k:
            for y in range(int(ys.min()),int(ys.max())+1,max(1,k//2)):
                for x in range(int(xs.min()),int(xs.max())+1,max(1,k//2)):
                    if np.any(lab[y:min(h,y+k),x:min(w,x+k)]==i):boxes.append(at(y+k/2,x+k/2))
    return sorted(set(boxes)),kept

def channels(b,p):return torch.cat([b['raw'].float(),p['mean'],p['boundary'],p['skeleton'],p['uncertainty']],1)
@torch.no_grad()
def apply_refinement(refiner,b,p,c,threshold=None,raw_threshold=None):
    x=channels(b,p);k=c['crop_size'];final=p['mean'].clone();region=torch.zeros_like(final);hard=torch.zeros_like(final);patch_count=0
    for i in range(len(x)):
        u=p['uncertainty'][i,0].cpu().numpy();f=b['fov'][i,0].cpu().numpy();raw=p['variance'][i,0].cpu().numpy() if raw_threshold is not None else None;boxes,mask=boxes_and_mask(u,f,c,raw,raw_threshold if raw is not None else threshold);hard[i,0]=torch.as_tensor(mask,device=x.device)
        if not boxes:continue
        total=torch.zeros_like(final[i]);count=torch.zeros_like(total);patch_count+=len(boxes)
        for j in range(0,len(boxes),c['refine_batch']):
            chunk=boxes[j:j+c['refine_batch']];patches=torch.stack([x[i,:,y:y+k,z:z+k] for y,z in chunk]);q=refiner(patches).float().sigmoid()
            for (y,z),v in zip(chunk,q):total[:,y:y+k,z:z+k]+=v;count[:,y:y+k,z:z+k]+=1
        mask=(count>0)&b['fov'][i].bool();region[i]=mask;mean=p['mean'][i];weight=p['uncertainty'][i];final[i]=torch.where(mask,mean*(1-weight)+(total/count.clamp_min(1))*weight,mean)
    return final*b['fov'],region,hard,patch_count

@torch.no_grad()
def make_cache(model,loader,c,dev):
    from .utils import batch_to
    data=[];model.eval()
    for batch in loader:
        b=batch_to(batch,dev);p=mc_predict(model,b,c);x=channels(b,p).cpu().numpy();y=b['vessel'].cpu().numpy();f=b['fov'].cpu().numpy()
        for i in range(len(x)):
            boxes,hard=boxes_and_mask(x[i,6],f[i,0],c);data.append((x[i],y[i],f[i],boxes,hard))
    return data

class Patches(Dataset):
    def __init__(self,cache,c,seed,validation=False):
        self.cache=cache;self.c=c;self.val=validation;self.entries=[];rng=np.random.default_rng(seed);k=c['crop_size'];n=c['patches_per_image']
        for i,(x,y,f,boxes,hard) in enumerate(cache):
            h,w=y.shape[1:];hard_n=round(n*c['hard_fraction']);chosen=list(boxes) if validation else [boxes[j] for j in rng.choice(len(boxes),size=hard_n,replace=len(boxes)<hard_n)] if boxes else []
            self.entries.extend((i,a,b,True) for a,b in chosen)
            if validation:continue
            # Integral image enumerates all valid vessel-rich windows; no rejection-loop failure.
            v=y[0]*f[0];ii=np.pad(v,((1,0),(1,0))).cumsum(0).cumsum(1);s=ii[k:,k:]-ii[:-k,k:]-ii[k:,:-k]+ii[:-k,:-k];coords=np.argwhere(s>=c['min_vessel_fraction']*k*k)
            if not len(coords):continue
            for a,b in coords[rng.choice(len(coords),size=n-len(chosen),replace=len(coords)<n-len(chosen))]:self.entries.append((i,int(a),int(b),False))
        if not self.entries:raise ValueError('No eligible refinement crops; check FOV, uncertainty and vessel labels.')
    def __len__(self):return len(self.entries)
    def __getitem__(self,j):
        i,a,b,hard=self.entries[j];x,y,f,_,m=self.cache[i];k=self.c['crop_size'];sl=np.s_[...,a:a+k,b:b+k];mask=(m[None] if hard else f)*f;return torch.from_numpy(x[sl].copy()),torch.from_numpy(y[sl].copy()),torch.from_numpy(mask[sl].astype('float32').copy())
