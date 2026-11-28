import torch
from torch.nn import functional as F

def mean_mask(x,m):return (x*m).sum()/m.sum().clamp_min(1)
def dice_loss(p,y,m,eps=1e-6):
    p=p.float()*m;y=y.float()*m;dims=tuple(range(1,p.ndim));return (1-(2*(p*y).sum(dims)+eps)/(p.sum(dims)+y.sum(dims)+eps)).mean()
def bce_dice(logits,y,m):return mean_mask(F.binary_cross_entropy_with_logits(logits.float(),y.float(),reduction='none'),m)+dice_loss(logits.sigmoid(),y,m)
def focal(logits,y,m,alpha=.75,gamma=2):
    l=F.binary_cross_entropy_with_logits(logits.float(),y.float(),reduction='none');pt=torch.exp(-l);a=y*alpha+(1-y)*(1-alpha);return mean_mask(a*(1-pt)**gamma*l,m)
def erode(x):return torch.minimum(-F.max_pool2d(-x,(3,1),1,(1,0)),-F.max_pool2d(-x,(1,3),1,(0,1)))
def open_(x):return F.max_pool2d(erode(x),3,1,1)
def soft_skeleton(x,n):
    x=x.float();s=F.relu(x-open_(x))
    for _ in range(n):x=erode(x);d=F.relu(x-open_(x));s=s+F.relu(d-s*d)
    return s

def cldice_loss(p,y,sk,m,n=10,eps=1e-6):
    p=p.float()*m;y=y*m;sk=sk*m;s=soft_skeleton(p,n)*m;dim=(1,2,3);prec=((s*y).sum(dim)+eps)/(s.sum(dim)+eps);sens=((sk*p).sum(dim)+eps)/(sk.sum(dim)+eps);return (1-2*prec*sens/(prec+sens+eps)).mean()
def consistency(p1,p2,b):
    # Map view-1 pixel positions through inverse view-1 and forward view-2 affine.
    n,_,h,w=p1.shape;device=p1.device;a=b['matrix'].float();c=b['matrix2'].float();row=a.new_tensor([0,0,1]).expand(n,1,3);a=torch.cat([a,row],1);c=torch.cat([c,row],1);m=c@torch.linalg.inv(a)
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij');grid=torch.stack([xx,yy,torch.ones_like(xx)],-1).float().reshape(1,-1,3).expand(n,-1,-1);xy=(grid@m.transpose(1,2))[...,:2].reshape(n,h,w,2);xy=2*xy/xy.new_tensor([max(w-1,1),max(h-1,1)])-1
    p2w=F.grid_sample(p2.float(),xy,align_corners=True);f2=F.grid_sample(b['fov2'].float(),xy,mode='nearest',align_corners=True);return mean_mask((p1.float()-p2w).square(),b['fov']*f2)
def proposed_loss(o,b,c,other=None,domain_enabled=False):
    y,m=b['vessel'],b['fov'];p=o['vessel'].sigmoid();parts={'dice':dice_loss(p,y,m),'focal':focal(o['vessel'],y,m,c['focal_alpha'],c['focal_gamma'])};total=parts['dice']+parts['focal']
    if o['boundary'] is not None:parts['boundary']=bce_dice(o['boundary'],b['boundary'],m);total=total+c['boundary_weight']*parts['boundary']
    if o['skeleton'] is not None:
        parts['cldice']=cldice_loss(p,y,b['skeleton'],m,c['soft_skeleton_iters']);parts['skeleton']=bce_dice(o['skeleton'],b['skeleton'],m);total=total+c['cldice_weight']*parts['cldice']+c['skeleton_weight']*parts['skeleton']
    if o['coarse'] is not None:
        sz=o['coarse'].shape[-2:];yc=F.adaptive_max_pool2d(y,sz);mc=F.adaptive_max_pool2d(m,sz);parts['coarse']=bce_dice(o['coarse'],yc,mc);total=total+c['coarse_weight']*parts['coarse']
    if other is not None:parts['consistency']=consistency(p,other['vessel'].sigmoid(),b);total=total+c['consistency_weight']*parts['consistency']
    if domain_enabled:parts['domain']=F.cross_entropy(o['domain'],b['domain']);total=total+c['domain_weight']*parts['domain']
    return total,{k:float(v.detach()) for k,v in parts.items()}
