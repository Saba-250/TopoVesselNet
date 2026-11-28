"""Main architecture, sparse GAT, gradient reversal, and regional U-Net."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


def resize(x,size):return F.interpolate(x,size=size,mode='bilinear',align_corners=False) if x.shape[-2:]!=tuple(size) else x
def norm(c):return nn.GroupNorm(math.gcd(c,8) if c>=16 else max(1,math.gcd(c,4)),c)
def conv(a,b,k=3,s=1,d=1):return nn.Sequential(nn.Conv2d(a,b,k,s,(k//2)*d,dilation=d,bias=False),norm(b),nn.GELU())
class Res(nn.Module):
    def __init__(self,a,b,s=1,d=1):
        super().__init__();self.a=conv(a,b,3,s,d);self.b=nn.Sequential(nn.Conv2d(b,b,3,padding=d,dilation=d,bias=False),norm(b));self.skip=nn.Conv2d(a,b,1,s,bias=False) if a!=b or s!=1 else nn.Identity()
    def forward(self,x):return F.gelu(self.b(self.a(x))+self.skip(x))
class MultiDil(nn.Module):
    def __init__(self,c,ds):
        super().__init__();self.br=nn.ModuleList([conv(c,max(4,c//3),3,d=d) for d in ds]);self.out=conv(max(4,c//3)*len(ds),c,1)
    def forward(self,x):return x+self.out(torch.cat([b(x) for b in self.br],1))
class Local(nn.Module):
    def __init__(self,w):
        super().__init__();self.layers=nn.ModuleList([Res(1,w),Res(w,w*2,2),nn.Sequential(Res(w*2,w*4,2),MultiDil(w*4,[1,2,4])),nn.Sequential(Res(w*4,w*8,2),MultiDil(w*8,[1,3,5]))]);self.channels=[w,w*2,w*4,w*8]
    def forward(self,x):
        out=[]
        for m in self.layers:x=m(x);out.append(x)
        return out
class Global(nn.Module):
    def __init__(self,c):
        super().__init__();self.kind=c['backbone']
        if self.kind=='convnext_tiny':
            from torchvision.models import convnext_tiny,ConvNeXt_Tiny_Weights
            self.net=convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if c['pretrained'] else None).features;self.channels=[96,192,384,768]
        elif self.kind=='tiny_test':
            if c['pretrained']:raise ValueError('tiny_test cannot use pretrained weights')
            w=c['width'];self.channels=[w,w*2,w*4,w*8];self.net=nn.ModuleList([Res(3,w,4),Res(w,w*2,2),Res(w*2,w*4,2),Res(w*4,w*8,2)])
        else:raise ValueError(self.kind)
    def forward(self,x):
        ys=[]
        for i,m in enumerate(self.net):
            x=m(x)
            if self.kind=='tiny_test' or i in [1,3,5,7]:ys.append(x)
        return ys
class ASPP(nn.Module):
    def __init__(self,a,b,p):
        super().__init__();n=max(8,b//4);self.br=nn.ModuleList([conv(a,n,1)]+[conv(a,n,3,d=d) for d in [3,6,9]]);self.pool=nn.Sequential(nn.AdaptiveAvgPool2d(1),conv(a,n,1));self.out=nn.Sequential(conv(n*5,b,1),nn.Dropout2d(p))
    def forward(self,x):return self.out(torch.cat([m(x) for m in self.br]+[resize(self.pool(x),x.shape[-2:])],1))

class SparseGAT(nn.Module):
    """GAT with directed src→dst edges, self loops supplied by caller."""
    def __init__(self,cin,cout,heads,p):
        super().__init__();self.h=heads;self.c=cout;self.proj=nn.Linear(cin,heads*cout,bias=False);self.a_src=nn.Parameter(torch.empty(heads,cout));self.a_dst=nn.Parameter(torch.empty(heads,cout));self.bias=nn.Parameter(torch.zeros(heads*cout));self.attn_drop=nn.Dropout(p);self.feat_drop=nn.Dropout(p);nn.init.xavier_uniform_(self.a_src);nn.init.xavier_uniform_(self.a_dst)
    def forward(self,x,edge):
        src,dst=edge;z=self.proj(self.feat_drop(x)).reshape(-1,self.h,self.c);n=z.shape[0]
        # float32 segmented softmax for numerical stability under AMP.
        e=F.leaky_relu((z[src]*self.a_src).sum(-1)+(z[dst]*self.a_dst).sum(-1),.2).float();index=dst[:,None].expand(-1,self.h)
        maxima=torch.full((n,self.h),-torch.inf,device=z.device).scatter_reduce_(0,index,e.detach(),reduce='amax',include_self=True)
        ex=(e-maxima[dst]).exp();den=torch.zeros((n,self.h),device=z.device).index_add(0,dst,ex);a=self.attn_drop(ex/den[dst].clamp_min(1e-12)).to(z.dtype)
        out=torch.zeros_like(z).index_add(0,dst,z[src]*a[...,None]);return out.reshape(n,-1)+self.bias

@torch.no_grad()
def graph_geometry(p,c):
    """p is a single 2-D coarse probability grid; geometry detached."""
    a=p.detach().float().cpu().numpy();coords=np.argwhere(skeletonize(a>=c['coarse_threshold']));n=len(coords)
    if n<c['min_nodes']:return None,n
    gy,gx=np.gradient(a);ang=np.arctan2(gy[tuple(coords.T)],gx[tuple(coords.T)])
    if c.get('graph_orientation')=='tangent':ang=ang+np.pi/2
    ang=np.mod(ang,np.pi);ds,ids=cKDTree(coords).query(coords,k=min(c['knn']+1,n));ds=np.asarray(ds).reshape(n,-1);ids=np.asarray(ids).reshape(n,-1)
    dst=np.repeat(np.arange(n),ids.shape[1]);src=ids.ravel();dist=ds.ravel();delta=np.abs(ang[src]-ang[dst]);delta=np.minimum(delta,np.pi-delta)
    keep=(dist<=c['max_distance'])&(delta<np.deg2rad(c['max_angle']));edges=np.stack([src[keep],dst[keep]]) # includes self loops
    return (coords,ang,edges),n

def splat(values,xy,h,w):
    """Differentiable bilinear splatting; xy in pixel grid y,x order."""
    y,x=xy.unbind(-1);y0=y.floor();x0=x.floor();fy=y-y0;fx=x-x0;out=values.new_zeros((h*w,values.shape[1]));weight=values.new_zeros((h*w,1))
    for yy,xx,ww in [(y0,x0,(1-fy)*(1-fx)),(y0+1,x0,fy*(1-fx)),(y0,x0+1,(1-fy)*fx),(y0+1,x0+1,fy*fx)]:
        good=(yy>=0)&(yy<h)&(xx>=0)&(xx<w);idx=(yy[good].long()*w+xx[good].long());v=ww[good,None].to(values.dtype);out=out.index_add(0,idx,values[good]*v);weight=weight.index_add(0,idx,v)
    return (out/weight.clamp_min(1e-6)).T.reshape(values.shape[1],h,w)

class VascularGraph(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.c=c;self.g1=SparseGAT(d+4,d//4,4,c['dropout']);self.g2=SparseGAT(d,d,1,c['dropout']);self.drop=nn.Dropout(c['dropout']);self.post=conv(d,d);self.last_stats=[]
    def forward(self,x,coarse,active=True):
        self.last_stats=[]
        if not active:return torch.zeros_like(x)
        b,d,h,w=x.shape;results=[];valid=[]
        for i in range(b):
            geom,n=graph_geometry(coarse[i,0].sigmoid(),self.c)
            if geom is None:results.append(torch.zeros_like(x[i]));valid.append(False);self.last_stats.append({'nodes':n,'edges':0,'bypassed':True});continue
            xy,angle,edge=geom;xy=torch.as_tensor(xy,device=x.device,dtype=torch.float32);edge=torch.as_tensor(edge,device=x.device,dtype=torch.long);ang=torch.as_tensor(angle,device=x.device,dtype=x.dtype)
            # Bilinear sampling at integer grid centres (equivalent to exact gather).
            y0=xy[:,0].long();x0=xy[:,1].long();f=x[i,:,y0,x0].T;prob=coarse[i,0,y0,x0].sigmoid();normxy=xy/xy.new_tensor([max(h-1,1),max(w-1,1)]);feat=torch.cat([f,normxy[:,[1,0]].to(f.dtype),prob[:,None].to(f.dtype),ang[:,None]],1)
            z=self.g2(self.drop(F.elu(self.g1(feat,edge))),edge);results.append(splat(z,xy,h,w));valid.append(True);self.last_stats.append({'nodes':n,'edges':edge.shape[1],'bypassed':False})
        out=self.post(torch.stack(results));return out*out.new_tensor(valid).view(-1,1,1,1)
class Gate(nn.Module):
    def __init__(self,g,l,d,f,gate=True,graph=True):
        super().__init__();self.g=conv(g,f,1);self.l=conv(l,f,1) if l else None;self.gate=nn.Conv2d(f*2,1,1) if l and gate else None;self.merge=conv(f*2,f,1) if l and not gate else None;self.topo=nn.Conv2d(d,f,1,bias=False) if graph else None;self.out=conv(f,f)
    def forward(self,g,l,t,size):
        a=resize(self.g(g),size)
        if self.l is not None:
            b=resize(self.l(l),size);pair=torch.cat([a,b],1)
            if self.gate is not None:z=self.gate(pair).sigmoid();a=(1-z)*a+z*b
            else:a=self.merge(pair)
        if self.topo is not None:a=a+resize(self.topo(t),size)
        return self.out(a)
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,strength):ctx.strength=strength;return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -ctx.strength*g,None

ABLATIONS={f'A{i:02}':i for i in range(1,10)}
class TopoVesselNet(nn.Module):
    def __init__(self,c,ablation='A09',domains=0):
        super().__init__();self.c=c;self.level=ABLATIONS[ablation];w=c['width'];d=w*8;f=w*4;self.global_encoder=Global(c);gch=self.global_encoder.channels;self.local=Local(w) if self.level>=2 else None;lch=self.local.channels if self.local else [0]*4
        self.gproj=conv(gch[-1],d,1);self.lproj=conv(lch[-1],d,1) if self.local else None;inp=d*(2 if self.local else 1)
        self.aspp=ASPP(inp,d,c['dropout']) if self.level>=3 else conv(inp,d,1);self.coarse=nn.Conv2d(d,1,1) if self.level>=5 else None;self.graph=VascularGraph(d,c) if self.level>=5 else None
        self.gates=nn.ModuleList([Gate(gch[j],lch[j],d,f,self.level>=4,self.level>=5) for j in [3,2,1,0]])
        self.dec=nn.ModuleList();a=d
        for i,b in enumerate([d,w*4,w*2,w]):
            self.dec.append(nn.Sequential(Res(a+f,b),nn.Dropout2d(c['dropout']) if i>=2 else nn.Identity()));a=b
        self.vessel=nn.Conv2d(w,1,1);self.boundary=nn.Conv2d(w,1,1) if self.level>=6 else None;self.skeleton=nn.Conv2d(w,1,1) if self.level>=7 else None
        self.domain=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(d,128),nn.GELU(),nn.Dropout(c['dropout']),nn.Linear(128,domains)) if domains>1 else None
    def forward(self,rgb,green,graph_active=True):
        g=self.global_encoder(rgb);l=self.local(green) if self.local else [None]*4;bs=self.c['bottleneck_size'];size=(bs,bs);x=resize(self.gproj(g[-1]),size)
        if self.local:x=torch.cat([x,resize(self.lproj(l[-1]),size)],1)
        x=self.aspp(x);coarse=self.coarse(x) if self.coarse is not None else None;t=self.graph(x,coarse,graph_active) if self.graph is not None else torch.zeros_like(x)
        domain=self.domain(GRL.apply(x,self.c['grl'])) if self.domain is not None else None
        for i,j in enumerate([3,2,1,0]):
            sz=tuple(min(rgb.shape[-2+k],bs*2**(i+1)) for k in range(2));skip=self.gates[i](g[j],l[j],t,sz);x=self.dec[i](torch.cat([resize(x,sz),skip],1))
        x=resize(x,rgb.shape[-2:]);v=self.vessel(x);return {'vessel':v,'boundary':self.boundary(x) if self.boundary is not None else None,'skeleton':self.skeleton(x) if self.skeleton is not None else None,'coarse':coarse,'domain':domain}
    def enable_mc(self):
        self.eval()
        for root in [self.aspp,self.graph,self.dec[-2],self.dec[-1]]:
            if root is not None:
                for m in root.modules():
                    if isinstance(m,(nn.Dropout,nn.Dropout2d)):m.train()

class RefinementUNet(nn.Module):
    def __init__(self,w=32):
        super().__init__();self.e1=Res(7,w);self.e2=Res(w,w*2,2);self.e3=Res(w*2,w*4,2);self.d2=Res(w*6,w*2);self.d1=Res(w*3,w);self.out=nn.Conv2d(w,1,1)
    def forward(self,x):
        a=self.e1(x);b=self.e2(a);c=self.e3(b);d=self.d2(torch.cat([resize(c,b.shape[-2:]),b],1));return self.out(self.d1(torch.cat([resize(d,a.shape[-2:]),a],1)))
