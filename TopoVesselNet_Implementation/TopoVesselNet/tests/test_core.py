import numpy as np, torch, pytest
from topovesselnet.utils import config
from topovesselnet.model import TopoVesselNet,RefinementUNet,graph_geometry,SparseGAT,splat,GRL
from topovesselnet.data import structural,letterbox,restore,synthetic,prepare_manifest,split
from topovesselnet.losses import proposed_loss,consistency
from topovesselnet.refine import mc_predict,apply_refinement
from topovesselnet.metrics import overlap,cldice,calibration,select_threshold,paired
from topovesselnet.baselines import Baseline,NAMES

torch.set_num_threads(2)
def tiny():return config(overrides=dict(width=8,size=64,bottleneck_size=8,backbone='tiny_test',pretrained=False,graph_warmup=0,min_nodes=2,mc_passes=3,crop_size=16,min_component=2,soft_skeleton_iters=2))
def test_geometry_and_gradients():
    c=tiny();a=torch.zeros(16,16);a[6:8,2:14]=.9;g,n=graph_geometry(a,c);assert n>=2;coords,ang,edges=g;assert edges.shape[0]==2
    x=torch.randn(n,12,requires_grad=True);gat=SparseGAT(12,4,2,.0);o=gat(x,torch.from_numpy(edges));m=splat(o,torch.from_numpy(coords).float(),16,16);m.square().sum().backward();assert x.grad is not None and x.grad.abs().sum()>0
    v=torch.tensor([2.],requires_grad=True);GRL.apply(v,1.).sum().backward();assert v.grad.item()==-1

def test_network_loss_refinement():
    c=tiny();model=TopoVesselNet(c,domains=2);r=torch.randn(2,3,64,64);g=torch.rand(2,1,64,64);o=model(r,g);y=(torch.rand(2,1,64,64)>.8).float();f=torch.ones_like(y);b=dict(rgb=r,green=g,raw=r.sigmoid(),vessel=y,boundary=y,skeleton=y,fov=f,domain=torch.tensor([0,1]),matrix=torch.eye(2,3).repeat(2,1,1),matrix2=torch.eye(2,3).repeat(2,1,1),fov2=f);assert o['vessel'].shape==y.shape;loss,_=proposed_loss(o,b,c,o,True);loss.backward();assert model.skeleton.weight.grad.abs().sum()>0;assert model.coarse.weight.grad.abs().sum()>0;assert abs(consistency(y,y,b).item())<1e-6
    q=mc_predict(model,b,c);assert q['variance'].max()>0;rr=RefinementUNet(8);p,reg,hard,n=apply_refinement(rr,b,q,c);assert p.shape==y.shape;assert torch.equal(p[reg==0],q['mean'][reg==0]);assert p.min()>=0 and p.max()<=1

def test_data_and_splits(tmp_path):
    mf=synthetic(tmp_path/'data');d=prepare_manifest(tmp_path,tmp_path/'manifest.csv',mf);assert len(d)==88
    for ds in ['STARE','CHASE_DB1']:
        seen=[]
        for k in range(5):
            a,b,c=split(d,target=ds,fold=k);assert not set(a.subject_id)&set(c.subject_id);seen+=list(c.image_id)
        assert len(seen)==len(set(seen))==len(d[d.dataset==ds])
    a,b,c=split(d);assert (len(a),len(b),len(c))==(16,4,20)
    x=np.zeros((40,50),np.uint8);x[8:20,10:15]=1;z,m=letterbox(x,64,True);assert restore(z,m,True).shape==x.shape;_,s,_,_=structural(x);assert s.any()

def test_metrics():
    a=np.zeros((16,16),bool);a[5:8,2:13]=1;m=np.ones_like(a);r=overlap(a,a,m);assert r['dice']==r['f1']==1;assert cldice(a,a,m)==1;assert calibration(a.astype(float),a,m)[0]==0;assert 0<=select_threshold([(a.astype(float),a,m)])<=1;assert paired([1,2,3],[0,1,2])['effect']==1

@pytest.mark.parametrize('name',NAMES)
def test_baseline_shape(name):
    c=tiny();m=Baseline(name,c).eval()
    with torch.no_grad():p=m(torch.randn(1,3,64,64))['vessel']
    assert p.shape==(1,1,64,64) and torch.isfinite(p).all()

def test_convnext_real_backbone():
    c=tiny();c['backbone']='convnext_tiny';m=TopoVesselNet(c).eval()
    with torch.no_grad():o=m(torch.randn(1,3,64,64),torch.randn(1,1,64,64))
    assert o['vessel'].shape==(1,1,64,64)
