"""Metrics use FOV only. Structural definitions are explicit and tested."""
import numpy as np
from scipy import ndimage as ndi, stats
from skimage.morphology import skeletonize
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from scipy.optimize import linear_sum_assignment
from .data import structural
EPS=1e-12

def ratio(a,b):return float(a/b) if b else float('nan')
def overlap(p,y,m):
    p=p.astype(bool)&m;y=y.astype(bool)&m;tp=(p&y).sum();fp=(p&~y&m).sum();fn=(~p&y&m).sum();tn=(~p&~y&m).sum();d=ratio(2*tp,2*tp+fp+fn)
    return dict(accuracy=ratio(tp+tn,tp+tn+fp+fn),sensitivity=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),precision=ratio(tp,tp+fp),f1=d,dice=d,iou=ratio(tp,tp+fp+fn),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn))
def cldice(p,y,m):
    p=p.astype(bool)&m;y=y.astype(bool)&m;s=skeletonize(p);t=skeletonize(y);a=ratio((s&y).sum(),s.sum());b=ratio((t&p).sum(),t.sum());return 2*a*b/(a+b) if np.isfinite(a+b) and a+b>0 else (1. if not p.any() and not y.any() else 0.)
def nearest_dist(m):return ndi.distance_transform_edt(~m) if m.any() else np.full(m.shape,np.inf)
def branch_connectivity(s,t,p,tol=3):
    # Decompose reference skeleton into chains by removing junction pixels; each chain is preserved
    # if endpoints are matched to the same predicted connected component and >=80% of chain is covered.
    _,_,_,junction=structural(t);chains,n=ndi.label(t&~junction.astype(bool),np.ones((3,3)));pl,_=ndi.label(p,np.ones((3,3)));dist,idx=ndi.distance_transform_edt(~p,return_indices=True) if p.any() else (np.full(p.shape,np.inf),np.zeros((2,*p.shape),int));valid=0;kept=0
    for k in range(1,n+1):
        q=chains==k
        if q.sum()<2:continue
        valid+=1;pts=np.argwhere(q);near=dist[q]<=tol;labs=pl[tuple(idx[:,q])];labs=labs[near];
        if len(labs) and near.mean()>=.8 and np.bincount(labs).max()/len(pts)>=.8:kept+=1
    return ratio(kept,valid)
def topology(p,y,m):
    p=p.astype(bool)&m;y=y.astype(bool)&m;s=skeletonize(p);t=skeletonize(y);_,_,ep,bp=structural(p);_,_,et,bt=structural(y)
    # Cluster adjacent bifurcation pixels, match centroids one-to-one within 3px.
    def centers(b):
        lab,n=ndi.label(b,np.ones((3,3)));return np.asarray(ndi.center_of_mass(b,lab,range(1,n+1))).reshape(-1,2)
    a,b=centers(bp),centers(bt);matches=0
    if len(a) and len(b):
        d=np.linalg.norm(a[:,None]-b[None,:],axis=2);i,j=linear_sum_assignment(np.where(d<=3,d,1e6));matches=int((d[i,j]<=3).sum())
    lab,n=ndi.label(p,np.ones((3,3)));counts=np.bincount(lab.ravel())[1:];return dict(cldice=cldice(p,y,m),centreline_dice=ratio(2*(s&t).sum(),s.sum()+t.sum()),connectivity=branch_connectivity(s,t,p),bifurcation=ratio(matches,len(b)),endpoint_error=ratio(abs(ep.sum()-et.sum()),et.sum()),isolated_components=int((counts<20).sum()))
def calibration(prob,y,m,bins=15):
    p=prob[m];t=y[m].astype(bool);conf=np.maximum(p,1-p);correct=(p>=.5)==t;inds=np.minimum((conf*bins).astype(int),bins-1);ece=0.;rows=[]
    for k in range(bins):
        z=inds==k
        if z.any():a=correct[z].mean();c=conf[z].mean();ece+=z.mean()*abs(a-c);rows.append((k,z.sum(),a,c))
    return float(ece),rows

def risk_coverage(u,error,m):
    a=u[m];e=error[m].astype(float);order=np.argsort(a,kind='stable');e=e[order];risk=np.cumsum(e)/np.arange(1,len(e)+1);cov=np.arange(1,len(e)+1)/len(e);rho=stats.spearmanr(a,error[m]).statistic if np.ptp(a)>0 and np.ptp(error[m].astype(int))>0 else np.nan;idx=np.unique(np.linspace(0,len(e)-1,min(101,len(e)),dtype=int));return float(risk.mean()),float(rho),cov[idx],risk[idx]
def evaluate(prob,y,m,threshold,unc=None,before=None,region=None,hard=None,bins=15):
    m=m.astype(bool);y=y.astype(bool);p=prob>=threshold;out=overlap(p,y,m);out.update(topology(p,y,m));t=y[m];v=prob[m];out['roc_auc']=roc_auc_score(t,v) if len(np.unique(t))==2 else np.nan
    if len(np.unique(t))==2:precision,recall,_=precision_recall_curve(t,v);out['pr_auc']=auc(recall,precision)
    else:out['pr_auc']=np.nan
    out['ece'],reliability=calibration(prob,y,m,bins);curves={'reliability':reliability}
    if unc is not None:
        base=p if before is None else before>=threshold;out['aurc'],out['uncertainty_error'],cov,risk=risk_coverage(unc,base!=y,m);curves.update(coverage=cov.tolist(),risk=risk.tolist())
    if before is not None:
        out['ece_before'],_=calibration(before,y,m,bins);out['ece_after']=out['ece'];out['refined_area']=100*ratio((region.astype(bool)&m).sum(),m.sum()) if region is not None else 0
        if hard is not None:
            hm=hard.astype(bool)&m
            # Compute skeletons globally then restrict support to the same fixed hard-region mask.
            def hard_cl(a):
                s=skeletonize(a&m)&hm;t=skeletonize(y&m)&hm;aa=ratio((s&y).sum(),s.sum());bb=ratio((t&a).sum(),t.sum());return 2*aa*bb/(aa+bb) if np.isfinite(aa+bb) and aa+bb>0 else 0.
            if hm.any():out.update(hard_dice_before=overlap(base,y,hm)['dice'],hard_dice_after=overlap(p,y,hm)['dice'],hard_cldice_before=hard_cl(base),hard_cldice_after=hard_cl(p))
    return out,curves

def calibre(p,y,m):
    p=p.astype(bool)&m;y=y.astype(bool)&m;sk=skeletonize(y);ps=skeletonize(p);dist,idx=ndi.distance_transform_edt(~sk,return_indices=True);width=2*ndi.distance_transform_edt(y);classes=np.where(width<3,0,np.where(width<=6,1,2));assigned=classes[tuple(idx)];dp=nearest_dist(p);rows=[]
    for i,name in enumerate(['thin','medium','thick']):
        a=(assigned==i)&m;t=sk&a;s=ps&a;r=overlap(p,y,a);rows.append(dict(calibre=name,sensitivity=r['sensitivity'],dice=r['dice'],centreline_dice=ratio(2*(s&t).sum(),s.sum()+t.sum()),missed_vessel_rate=ratio((t&(dp>2)).sum(),t.sum())))
    return rows

def select_threshold(predictions,grid=None):
    """Exact maximum pooled validation F1 on the PR curve; highest threshold breaks ties."""
    y=np.concatenate([np.asarray(t)[np.asarray(m,dtype=bool)].astype(bool) for p,t,m in predictions]);v=np.concatenate([np.asarray(p)[np.asarray(m,dtype=bool)] for p,t,m in predictions]);precision,recall,ths=precision_recall_curve(y,v);f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    if not len(ths) or not y.any():raise ValueError('No foreground in validation set; threshold cannot be selected')
    # Keep threshold in [0,1], use the highest threshold among numerically tied maxima.
    return float(ths[np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12))[-1]])
def summary(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)];n=len(a)
    if not n:return dict(n=0,mean=np.nan,sd=np.nan,ci_low=np.nan,ci_high=np.nan)
    avg=a.mean();sd=a.std(ddof=1) if n>1 else np.nan;d=stats.t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan;return dict(n=n,mean=avg,sd=sd,ci_low=avg-d,ci_high=avg+d)
def paired(a,b):
    d=np.asarray(a)-np.asarray(b);d=d[np.isfinite(d)&(d!=0)];n=len(d)
    if not n:return dict(n=0,p=1.,effect=0.)
    ranks=stats.rankdata(abs(d));return dict(n=n,p=float(stats.wilcoxon(d).pvalue),effect=float((ranks[d>0].sum()-ranks[d<0].sum())/ranks.sum()))
