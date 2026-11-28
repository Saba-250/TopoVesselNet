"""Training, checkpointing, validation, inference and reproducible output records."""
from pathlib import Path
import time, math, json, warnings
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader
from .utils import seed_all, device_of, batch_to, atomic_save, load_checkpoint, json_save
from .data import read_manifest, split, loader, read_mask, read_rgb, derive_fov, restore
from .model import TopoVesselNet, RefinementUNet, ABLATIONS
from .losses import proposed_loss, dice_loss
from .baselines import Baseline, LRS, baseline_loss
from .refine import mc_predict, apply_refinement, make_cache, Patches
from .metrics import cldice, select_threshold, evaluate, calibre, overlap


def build(c,name,ablation,domains,loading=False):
    c=dict(c)
    if loading:c['pretrained']=False # checkpoint already contains pretrained parameters
    if name=='topovesselnet':return TopoVesselNet(c,ablation,domains)
    if name not in ['unetpp','cenet','transunet','swin_unet','tffm','external']:c['pretrained']=False
    return Baseline(name,c)

def optim(model,c,name):
    if name=='topovesselnet':
        a=list(model.global_encoder.parameters());ids={id(p) for p in a};b=[p for p in model.parameters() if id(p) not in ids];groups=[dict(params=a,lr=c['backbone_lr']),dict(params=b,lr=c['lr'])]
    else:groups=[dict(params=model.parameters(),lr=c.get('baseline_lr') or LRS.get(name,c['lr']))]
    return torch.optim.AdamW(groups,weight_decay=c['weight_decay'])

def schedule(opt,c,epoch):
    for g in opt.param_groups:
        base=g.setdefault('base_lr',g['lr']);minimum=c['min_lr']*base/c['lr'];warm=c['warmup']
        if epoch<warm:lr=base*(epoch+1)/max(1,warm)
        else:lr=minimum+(base-minimum)*.5*(1+math.cos(math.pi*(epoch-warm)/max(1,c['epochs']-warm-1)))
        g['lr']=lr

def synchronize(dev):
    if dev.type=='cuda':torch.cuda.synchronize(dev)

@torch.no_grad()
def predict(model,b,c,refiner=None,mode='deterministic',tau=None,raw_tau=None,graph_active=True):
    model.eval()
    if mode=='deterministic':
        o=model(b['rgb'],b['green'],graph_active);p=o['vessel'].float().sigmoid()*b['fov'];return dict(prob=p,before=None,uncertainty=None,variance=None,boundary=o['boundary'].float().sigmoid()*b['fov'] if o['boundary'] is not None else None,skeleton=o['skeleton'].float().sigmoid()*b['fov'] if o['skeleton'] is not None else None,region=None,hard=None,patch_count=0)
    q=mc_predict(model,b,c);out=dict(prob=q['mean'],before=q['mean'],uncertainty=q['uncertainty'],variance=q['variance'],boundary=q['boundary'],skeleton=q['skeleton'],region=torch.zeros_like(q['mean']),hard=None,patch_count=0)
    if mode=='full':
        if refiner is None:raise ValueError('Full mode requires refinement checkpoint')
        refiner.eval();out['prob'],out['region'],out['hard'],out['patch_count']=apply_refinement(refiner,b,q,c,tau,raw_tau)
    return out

@torch.no_grad()
def val_score(model,dl,dev,active):
    model.eval();vals=[]
    for batch in dl:
        b=batch_to(batch,dev);p=model(b['rgb'],b['green'],active)['vessel'].sigmoid().cpu().numpy()
        for i in range(len(p)):vals.append(cldice(p[i,0]>=.5,batch['vessel'][i,0].numpy()>0,batch['fov'][i,0].numpy()>0))
    return float(np.mean(vals))

def train_main(model,train_dl,val_dl,c,name,ablation,domains,dev,out,resume=False):
    opt=optim(model,c,name);amp=c['amp'] and dev.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp);hist=[];best=-float('inf');bad=0;start=0
    latest=out/'stage1_last.pt';bestp=out/'stage1_best.pt'
    if resume and latest.exists():
        s=load_checkpoint(latest,dev);model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);scaler.load_state_dict(s['scaler']);hist=s['history'];best=s['best'];bad=s['bad'];start=s['epoch']+1
        # Deterministic per-epoch seeding + saved state for independent resumability.
        if s.get('finished'):model.load_state_dict(load_checkpoint(bestp,dev)['model']);return model
    for epoch in range(start,c['epochs']):
        seed_all(c['seed']+epoch*1009);schedule(opt,c,epoch);model.train();losses=[];parts={};nodes=edges=bypass=graphs=0;active=epoch>=c['graph_warmup'];t=time.perf_counter()
        if hasattr(train_dl.batch_sampler,'epoch'):train_dl.batch_sampler.epoch=epoch
        if train_dl.generator is not None:train_dl.generator.manual_seed(c['seed']+epoch*1009)
        for batch in train_dl:
            b=batch_to(batch,dev);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=amp):
                o=model(b['rgb'],b['green'],active)
                if name=='topovesselnet':
                    g=getattr(model,'graph',None)
                    if g is not None:
                        for a in g.last_stats:nodes+=a['nodes'];edges+=a['edges'];bypass+=int(a['bypassed']);graphs+=1
                    other=model(b['rgb2'],b['green2'],active) if 'rgb2' in b else None;loss,comp=proposed_loss(o,b,c,other,domains>1)
                else:loss,comp=baseline_loss(name,o,b,c)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss epoch {epoch}')
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),c['clip']);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
            for k,v in comp.items():parts.setdefault(k,[]).append(v)
        score=val_score(model,val_dl,dev,active);rec=dict(epoch=epoch+1,loss=np.mean(losses),val_cldice=score,lr=opt.param_groups[-1]['lr'],seconds=time.perf_counter()-t,graph_nodes=nodes/max(1,graphs),graph_edges=edges/max(1,graphs),graph_bypass=bypass/max(1,graphs),graph_images=graphs,**{k:np.mean(v) for k,v in parts.items()});hist.append(rec);pd.DataFrame(hist).to_csv(out/'stage1_history.csv',index=False)
        # Graph-enabled model selection begins after graph warm-up (except short smoke runs).
        eligible=name!='topovesselnet' or ABLATIONS[ablation]<5 or active or c['epochs']<=c['graph_warmup']
        if eligible:
            if score>best:best=score;bad=0;atomic_save(dict(model=model.state_dict(),epoch=epoch,best=best,graph_active=active),bestp)
            else:bad+=1
        finished=(bad>=c['patience'] or epoch+1==c['epochs']);atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),history=hist,best=best,bad=bad,epoch=epoch,finished=finished),latest)
        print(f'{out.name} | stage1 {epoch+1}/{c["epochs"]} loss={rec["loss"]:.4f} val_clDice={score:.4f} graph={graphs} bypass={rec["graph_bypass"]:.3f}',flush=True)
        if finished:break
    model.load_state_dict(load_checkpoint(bestp,dev)['model']);return model

def train_refiner(model,tr,va,c,dev,out,resume=False):
    refiner=RefinementUNet(c['width']).to(dev);bestp=out/'stage2_best.pt';latest=out/'stage2_last.pt';amp=c['amp'] and dev.type=='cuda'
    opt=torch.optim.AdamW(refiner.parameters(),lr=c['refine_lr'],weight_decay=c['weight_decay']);scaler=torch.amp.GradScaler('cuda',enabled=amp);hist=[];best=-float('inf');start=0
    if resume and latest.exists():
        st=load_checkpoint(latest,dev);refiner.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);scaler.load_state_dict(st['scaler']);best=st['best'];hist=st['history'];start=st['epoch']+1
        if st['finished']:refiner.load_state_dict(load_checkpoint(bestp,dev)['model']);return refiner
    model.eval();model.requires_grad_(False)
    seed_all(c['seed']+200001);train_cache=make_cache(model,tr,c,dev);val_cache=make_cache(model,va,c,dev)
    # Validation only uses real uncertainty-selected regions. Fail explicitly if absent.
    vds=Patches(val_cache,c,c['seed'],True);vdl=DataLoader(vds,batch_size=c['refine_batch'],shuffle=False);json_save(dict(train_images=len(train_cache),validation_images=len(val_cache),validation_crops=len(vds)),out/'refinement_cache_info.json')
    for epoch in range(start,c['refine_epochs']):
        seed_all(c['seed']+300001+epoch);ds=Patches(train_cache,c,c['seed']+epoch);dl=DataLoader(ds,batch_size=c['refine_batch'],shuffle=True,generator=torch.Generator().manual_seed(c['seed']+epoch));refiner.train();ll=[]
        for x,y,m in dl:
            x,y,m=x.to(dev),y.to(dev),m.to(dev);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,enabled=amp):loss=dice_loss(refiner(x).sigmoid(),y,m)
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(refiner.parameters(),c['clip']);scaler.step(opt);scaler.update();ll.append(float(loss.detach()))
        refiner.eval();scores=[]
        with torch.no_grad():
            for x,y,m in vdl:
                p=refiner(x.to(dev)).sigmoid().cpu().numpy();y=y.numpy();m=m.numpy()
                for a,b,d in zip(p,y,m):
                    r=overlap(a>=.5,b.astype(bool),d.astype(bool))['dice'];scores.append(r)
        score=float(np.nanmean(scores));score=score if np.isfinite(score) else 0.;hist.append(dict(epoch=epoch+1,loss=np.mean(ll),val_hard_dice=score,hard_crops=sum(e[-1] for e in ds.entries),random_crops=sum(not e[-1] for e in ds.entries)));pd.DataFrame(hist).to_csv(out/'stage2_history.csv',index=False)
        if score>best:best=score;atomic_save(dict(model=refiner.state_dict(),epoch=epoch,best=best),bestp)
        atomic_save(dict(model=refiner.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),history=hist,best=best,epoch=epoch,finished=epoch+1==c['refine_epochs']),latest);print(f'{out.name} | stage2 {epoch+1}/{c["refine_epochs"]} loss={np.mean(ll):.4f} hard Dice={score:.4f}',flush=True)
    refiner.load_state_dict(load_checkpoint(bestp,dev)['model']);return refiner

@torch.no_grad()
def validation_threshold(model,refiner,dl,c,dev,mode):
    seed_all(c['seed']+400001);pred=[]
    for batch in dl:
        b=batch_to(batch,dev);q=predict(model,b,c,refiner,mode)
        for i in range(len(q['prob'])):pred.append((q['prob'][i,0].cpu().numpy(),batch['vessel'][i,0].numpy()>0,batch['fov'][i,0].numpy()>0))
    return select_threshold(pred,c['threshold_grid'])

def get_models(run,dev):
    run=Path(run);meta=json.loads((run/'run.json').read_text());c=meta['config'];model=build(c,meta['model'],meta['ablation'],meta['domains'],True).to(dev);model.load_state_dict(load_checkpoint(run/'stage1_best.pt',dev)['model']);model.eval();ref=None
    if meta['mode']=='full':ref=RefinementUNet(c['width']).to(dev);ref.load_state_dict(load_checkpoint(run/'stage2_best.pt',dev)['model']);ref.eval()
    return model,ref,meta

@torch.no_grad()
def evaluate_split(model,refiner,df,c,dev,threshold,mode,out,save_predictions=True,corruption=None,tau=None,raw_tau=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pred_dir=out/'predictions';pred_dir.mkdir(exist_ok=True) if save_predictions else None;dl=loader(df,c,corruption=corruption);rows=[];cal=[];curves=[];inter=[];seed_all(c['seed']+500001)
    for j,batch in enumerate(dl):
        b=batch_to(batch,dev);q=predict(model,b,c,refiner,mode,tau,raw_tau);r=df.iloc[j];vals={k:v[0,0].detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in q.items()};p=vals['prob'];y=batch['vessel'][0,0].numpy()>0;f=batch['fov'][0,0].numpy()>0;meta=batch['meta'][0].numpy();raw=batch['raw'][0].numpy().transpose(1,2,0);native_y=read_mask(r['mask'])>0;native_f=read_mask(r.fov)>0 if r.fov else derive_fov(read_rgb(r.image))>0;native_p=restore(p,meta);ident=dict(dataset=r.dataset,image_id=r.image_id,subject_id=r.subject_id,seed=c['seed'])
        if c['metric_space']=='native':
            pp,yy,ff=native_p,native_y,native_f;u=restore(vals['uncertainty'],meta) if vals['uncertainty'] is not None else None;before=restore(vals['before'],meta) if vals['before'] is not None else None;region=restore(vals['region'],meta,True) if vals['region'] is not None else None;hard=restore(vals['hard'],meta,True) if vals['hard'] is not None else None
        else:pp,yy,ff,u,before,region,hard=p,y,f,vals['uncertainty'],vals['before'],vals['region'],vals['hard']
        metrics,curve=evaluate(pp,yy,ff,threshold,u,before,region,hard,c['ece_bins']);rows.append(dict(**ident,**metrics,patch_count=vals['patch_count']));curves.append(dict(**ident,**curve))
        if r.dataset=='DRIVE':cal.extend(dict(**ident,**x) for x in calibre(native_p>=threshold,native_y,native_f))
        if r.mask2:
            observer=read_mask(r.mask2)>0;z=overlap(observer,native_y,native_f);inter.append(dict(**ident,dice=z['dice'],cldice=cldice(observer,native_y,native_f)))
        if save_predictions:
            payload={k:v.astype('float32') for k,v in vals.items() if isinstance(v,np.ndarray)};payload.update(raw=raw.astype('float32'),gt=y.astype('uint8'),fov=f.astype('uint8'),binary=((p>=threshold)&f).astype('uint8'),meta=meta,threshold=np.float32(threshold));np.savez_compressed(pred_dir/f'{r.dataset}_{r.image_id}.npz',**payload)
    pd.DataFrame(rows).to_csv(out/'image_metrics.csv',index=False);pd.DataFrame(cal,columns=['dataset','image_id','subject_id','seed','calibre','sensitivity','dice','centreline_dice','missed_vessel_rate']).to_csv(out/'calibre.csv',index=False);pd.DataFrame(inter,columns=['dataset','image_id','subject_id','seed','dice','cldice']).to_csv(out/'observer_agreement.csv',index=False);json_save(curves,out/'curves.json');return pd.DataFrame(rows)

def profile(model,refiner,b,c,dev,mode,reps=5):
    result={'main_parameters':sum(p.numel() for p in model.parameters()),'refinement_parameters':sum(p.numel() for p in refiner.parameters()) if refiner is not None else 0,'device':str(dev),'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else None}
    with torch.no_grad():
        for m in ['deterministic']+(['full'] if refiner is not None else []):
            for _ in range(2):predict(model,b,c,refiner,m)
            synchronize(dev)
            if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
            times=[]
            for _ in range(reps):
                synchronize(dev);t=time.perf_counter();predict(model,b,c,refiner,m);synchronize(dev);times.append((time.perf_counter()-t)*1000)
            result[m+'_ms']=float(np.mean(times));result[m+'_ms_sd']=float(np.std(times,ddof=1));result[m+'_peak_gpu_gb']=torch.cuda.max_memory_allocated(dev)/1e9 if dev.type=='cuda' else None
        # torch profiler counts supported operator FLOPs only; CPU graph construction not included.
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as pr:predict(model,b,c,refiner,'deterministic')
            result['deterministic_supported_gflops']=sum(e.flops or 0 for e in pr.key_averages())/1e9
        except Exception as e:result['flops_error']=str(e)
    return result

def run(manifest,out,c,name='topovesselnet',ablation='A09',mode='within',target='DRIVE',fold=0,domain=True,device='auto',resume=False,skip_profile=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);dev=device_of(device);seed_all(c['seed']);df=read_manifest(manifest);tr,va,te=split(df,mode,target,fold,c['fold_seed']);domains=len(tr.dataset.unique()) if domain and mode=='lodo' and name=='topovesselnet' else 0;ids={d:i for i,d in enumerate(sorted(tr.dataset.unique()))};imode='full' if name=='topovesselnet' and ablation=='A09' else 'mc' if name=='topovesselnet' and ablation=='A08' else 'deterministic';meta=dict(config=c,model=name,ablation=ablation,experiment=mode,target=target,fold=fold,domains=domains,domain_requested=domain,mode=imode,manifest=str(Path(manifest).resolve()),status='training',synthetic=bool(c.get('synthetic',False)))
    if (out/'run.json').exists():
        old=json.loads((out/'run.json').read_text());keys=['config','model','ablation','experiment','target','fold','domains','domain_requested','manifest']
        if any(old.get(k)!=meta.get(k) for k in keys):raise ValueError('Run folder contains different configuration; choose another output directory')
        if not resume:raise FileExistsError('Run exists. Use --resume or a new output path.')
        if old.get('status')=='complete':print(f'Already complete: {out}');return old
    json_save(meta,out/'run.json')
    for x,n in zip([tr,va,te],['train','val','test']):x.to_csv(out/f'{n}_split.csv',index=False)
    train_dl=loader(tr,c,True,name=='topovesselnet' and ABLATIONS[ablation]>=8,mode=='lodo',domain_ids=ids);val_dl=loader(va,c,domain_ids=ids);model=build(c,name,ablation,domains).to(dev)
    train_main(model,train_dl,val_dl,c,name,ablation,domains,dev,out,resume);ref=None
    if imode=='full':ref=train_refiner(model,loader(tr,c,domain_ids=ids),val_dl,c,dev,out,resume)
    thr=validation_threshold(model,ref,val_dl,c,dev,imode);meta['threshold']=thr;meta['status']='evaluating';json_save(meta,out/'run.json')
    evaluate_split(model,ref,te,c,dev,thr,imode,out/'test')
    if not skip_profile:json_save(profile(model,ref,batch_to(next(iter(loader(te.iloc[:1],c))),dev),c,dev,imode),out/'profile.json')
    meta['status']='complete';json_save(meta,out/'run.json');return meta
