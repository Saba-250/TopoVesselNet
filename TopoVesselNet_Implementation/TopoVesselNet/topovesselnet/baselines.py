"""Independent binary-segmentation reference implementations.
These are not official repositories or verified exact paper reproductions.
Each adapter exposes the same dictionary interface as TopoVesselNet.
"""
import importlib, math
import torch
from torch import nn
from torch.nn import functional as F
from .model import conv, Res, resize, SparseGAT
from .losses import bce_dice, dice_loss, cldice_loss, mean_mask

NAMES=['unet','attention_unet','unetpp','cenet','sa_unet','iternet','transunet','swin_unet','resunetpp','tffm','ugir']
LRS=dict(zip(NAMES,[1e-3,5e-4,1e-4,2e-4,1e-3,1e-3,1e-4,1e-4,5e-4,2e-4,5e-4]))
class Double(nn.Module):
    def __init__(self,a,b):super().__init__();self.net=nn.Sequential(conv(a,b),conv(b,b))
    def forward(self,x):return self.net(x)
class Attention(nn.Module):
    def __init__(self,a,b):super().__init__();d=max(4,b//2);self.g=nn.Conv2d(a,d,1);self.x=nn.Conv2d(b,d,1);self.out=nn.Conv2d(d,1,1)
    def forward(self,g,x):return x*self.out(F.relu(self.g(resize(g,x.shape[-2:]))+self.x(x))).sigmoid()
class Spatial(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Conv2d(2,1,7,padding=3)
    def forward(self,x):return x*self.net(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1)).sigmoid()
class SE(nn.Module):
    def __init__(self,c):super().__init__();self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,max(4,c//8),1),nn.ReLU(),nn.Conv2d(max(4,c//8),c,1),nn.Sigmoid())
    def forward(self,x):return x*self.net(x)
class Context(nn.Module):
    def __init__(self,c):super().__init__();self.d=nn.ModuleList([conv(c,c,3,d=i) for i in [1,3,5]])
    def forward(self,x):return x+sum(m(x) for m in self.d)
class UNet(nn.Module):
    def __init__(self,a=3,w=32,att=False,res=False,spatial=False,context=False,depth=4):
        super().__init__();ch=[w*2**i for i in range(depth+1)];block=Res if res else Double;self.enc=nn.ModuleList([block(a if i==0 else ch[i-1],b) for i,b in enumerate(ch)]);self.center=nn.Sequential(Context(ch[-1]) if context else nn.Identity(),Spatial() if spatial else nn.Identity());self.att=nn.ModuleList([Attention(ch[i+1],ch[i]) for i in reversed(range(depth))]) if att else None;self.dec=nn.ModuleList([block(ch[i+1]+ch[i],ch[i]) for i in reversed(range(depth))]);self.out=nn.Conv2d(w,1,1)
    def forward(self,x):
        xs=[]
        for i,m in enumerate(self.enc):
            if i:x=F.max_pool2d(x,2)
            x=m(x);xs.append(x)
        x=self.center(x)
        for j,m in enumerate(self.dec):
            s=xs[-j-2];s=self.att[j](x,s) if self.att is not None else s;x=m(torch.cat([resize(x,s.shape[-2:]),s],1))
        return self.out(x)
class ResBackbone(nn.Module):
    def __init__(self,pretrained=False,large=False):
        super().__init__();from torchvision.models import resnet34,resnet50,ResNet34_Weights,ResNet50_Weights
        self.net=resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None) if large else resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None);self.net.fc=nn.Identity();self.channels=[64,256,512,1024,2048] if large else [64,64,128,256,512]
    def forward(self,x):
        n=self.net;a=n.relu(n.bn1(n.conv1(x)));b=n.layer1(n.maxpool(a));c=n.layer2(b);d=n.layer3(c);e=n.layer4(d);return [a,b,c,d,e]
class UNetPP(nn.Module):
    def __init__(self,c):
        super().__init__();self.back=ResBackbone(c['pretrained']);ch=self.back.channels;self.nodes=nn.ModuleDict({f'{i}_{j}':Double(ch[i]*j+ch[i+1],ch[i]) for j in range(1,5) for i in range(5-j)});self.head=nn.ModuleList([nn.Conv2d(ch[0],1,1) for _ in range(4)])
    def forward(self,x):
        v={(i,0):z for i,z in enumerate(self.back(x))};outs=[]
        for j in range(1,5):
            for i in range(5-j):v[i,j]=self.nodes[f'{i}_{j}'](torch.cat([v[i,k] for k in range(j)]+[resize(v[i+1,j-1],v[i,0].shape[-2:])],1))
            outs.append(resize(self.head[j-1](v[0,j]),x.shape[-2:]))
        return outs
class LatentTFFM(nn.Module):
    """Binary adaptation of feature-grid cosine-kNN graph reasoning, not centreline graph."""
    def __init__(self,c,d=64,g=24):
        super().__init__();self.g=g;self.compress=conv(c,d,1);self.g1=SparseGAT(d,d//4,4,.2);self.g2=SparseGAT(d,d,1,.2);self.fuse=conv(d*2,d);self.se=SE(d);self.spatial=Spatial();self.vessel=nn.Sequential(nn.Conv2d(d,1,1),nn.Sigmoid());self.expand=conv(d,c,1);self.mix=nn.Conv2d(c*2,c,1);self.out=conv(c*2,c,1)
    def forward(self,x):
        a=self.compress(x);g=min(self.g,a.shape[-1],a.shape[-2]);b=F.adaptive_avg_pool2d(a,g);aux=resize(F.adaptive_avg_pool2d(a,max(1,g//2)),(g,g));zs=[]
        for z in b:
            h=z.flatten(1).T;n=len(h);v=F.normalize(h.detach().float(),dim=1);ids=(v@v.T).topk(min(8,n),dim=1).indices.flatten();dst=torch.arange(n,device=x.device).repeat_interleave(min(8,n));edge=torch.stack([ids,dst]);r=self.g2(F.elu(self.g1(h,edge)),edge);zs.append(r.T.reshape(-1,g,g))
        a=self.spatial(self.se(self.fuse(torch.cat([torch.stack(zs),aux],1))));a=a*self.vessel(a);a=resize(self.expand(a),x.shape[-2:]);cat=torch.cat([x,a],1);gate=self.mix(cat).sigmoid();return gate*self.out(cat)+(1-gate)*x
class EncoderDecoder(nn.Module):
    def __init__(self,c,kind):
        super().__init__();self.kind=kind;self.swin=kind=='swin_unet';w=c['width']
        if self.swin:
            from torchvision.models import swin_t,Swin_T_Weights
            self.back=swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if c['pretrained'] else None).features;ch=[96,192,384,768]
        else:self.back=ResBackbone(c['pretrained'],kind=='transunet');ch=self.back.channels
        self.project=nn.ModuleList([conv(a,min(a,w*8),1) for a in ch]);ch=[min(a,w*8) for a in ch];d=ch[-1]
        self.center=Context(d) if kind=='cenet' else LatentTFFM(d) if kind=='tffm' else nn.Identity()
        if kind=='transunet':
            self.pos=nn.Parameter(torch.zeros(1,d,16,16));self.transformer=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,8 if d%8==0 else 4,batch_first=True,norm_first=True,dim_feedforward=d*4),4)
        else:self.transformer=None
        self.dec=nn.ModuleList([Double(ch[i+1]+ch[i],ch[i]) for i in reversed(range(len(ch)-1))]);self.out=nn.Conv2d(ch[0],1,1)
    def forward(self,x):
        if self.swin:
            z=x;v=[]
            for i,m in enumerate(self.back):
                z=m(z)
                if i in [1,3,5,7]:v.append(z.permute(0,3,1,2))
        else:v=self.back(x)
        v=[m(z) for m,z in zip(self.project,v)];z=self.center(v[-1]);
        if self.transformer is not None:
            h,w=z.shape[-2:];z=self.transformer((z+resize(self.pos,(h,w))).flatten(2).transpose(1,2)).transpose(1,2).reshape(z.shape)
        for m,s in zip(self.dec,reversed(v[:-1])):z=m(torch.cat([resize(z,s.shape[-2:]),s],1))
        return resize(self.out(z),x.shape[-2:])
class Iterative(nn.Module):
    def __init__(self,w,unc=False):
        super().__init__();self.first=UNet(3,w);self.unc=unc;self.refine=UNet(5 if unc else 4,max(8,w//2),res=True,depth=3);self.steps=3
    def forward(self,x):
        o=self.first(x);outs=[o]
        for _ in range(self.steps):
            p=o.sigmoid();a=[x,p]
            if self.unc:
                e=-(p*p.clamp_min(1e-6).log()+(1-p)*(1-p).clamp_min(1e-6).log())/math.log(2);a.append(e);o=o+e*self.refine(torch.cat(a,1))
            else:o=self.refine(torch.cat(a,1))
            outs.append(o)
        return outs
class Baseline(nn.Module):
    def __init__(self,name,c):
        super().__init__();self.name=name;w=c['width']
        if name=='unet':self.net=UNet(w=w)
        elif name=='attention_unet':self.net=UNet(w=w,att=True)
        elif name=='unetpp':self.net=UNetPP(c)
        elif name in ['cenet','tffm','transunet','swin_unet']:self.net=EncoderDecoder(c,name)
        elif name=='sa_unet':self.net=UNet(w=w,spatial=True)
        elif name in ['iternet','ugir']:self.net=Iterative(w,name=='ugir')
        elif name=='resunetpp':self.net=UNet(w=w,att=True,res=True,context=True)
        elif name=='external':
            # External module must expose build_model(config), returning logits Bx1xHxW or list of logits.
            module=importlib.import_module(c['external_module']);self.net=module.build_model(c)
        else:raise ValueError(name)
    def forward(self,rgb,green=None,graph_active=True):
        a=self.net(rgb);seq=a if isinstance(a,(list,tuple)) else [a];return dict(vessel=seq[-1],aux=seq,boundary=None,skeleton=None,coarse=None,domain=None)
    def enable_mc(self):self.eval()

def baseline_loss(name,o,b,c):
    y,m=b['vessel'],b['fov'];terms=[]
    for z in o['aux']:
        p=z.sigmoid();bc=mean_mask(F.binary_cross_entropy_with_logits(z.float(),y,reduction='none'),m)
        if name=='cenet':v=dice_loss(p,y,m)
        elif name in ['sa_unet','iternet','ugir']:v=bc
        elif name=='tffm':
            pp=p.float()*m;yy=y*m;tp=(pp*yy).sum();fn=((1-pp)*yy).sum();fp=(pp*(1-yy)*m).sum();v=1-(tp+1e-6)/(tp+.65*fn+.35*fp+1e-6)+cldice_loss(p,y,b['skeleton'],m,c['soft_skeleton_iters'])
        else:v=bce_dice(z,y,m)
        terms.append(v)
    loss=sum(terms)/len(terms);return loss,{'baseline_loss':float(loss.detach())}
