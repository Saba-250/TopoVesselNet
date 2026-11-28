import argparse, json, sys
from pathlib import Path
import torch, pandas as pd, numpy as np
from PIL import Image
from .utils import config,device_of,batch_to,json_save,seed_all
from .data import prepare_manifest,synthetic,DOMAINS,read_manifest,split,read_rgb,read_mask,derive_fov,letterbox,restore,preprocess
from .model import ABLATIONS
from .baselines import NAMES
from .engine import run,get_models,predict
from .experiments import jobs,execute,extras,transfer_from_drive
from .report import report

def main(argv=None):
    p=argparse.ArgumentParser(description='TopoVesselNet research implementation');p.add_argument('--threads',type=int,default=4,help='CPU torch threads');sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',default='datasets');a.add_argument('--manifest');a.add_argument('--out',default='data/manifest.csv');a.add_argument('--allow-partial',action='store_true')
    a=sub.add_parser('splits');a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);a.add_argument('--config')
    def common(a):
        a.add_argument('--config');a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);a.add_argument('--device',default='auto');a.add_argument('--skip-profile',action='store_true');a.add_argument('--resume',action='store_true')
    a=sub.add_parser('train');common(a);a.add_argument('--model',choices=['topovesselnet']+NAMES+['external'],default='topovesselnet');a.add_argument('--ablation',choices=list(ABLATIONS),default='A09');a.add_argument('--target',choices=DOMAINS,default='DRIVE');a.add_argument('--fold',type=int,default=0);a.add_argument('--mode',choices=['within','transfer','lodo'],default='within');a.add_argument('--no-domain',action='store_true');a.add_argument('--seed',type=int);a.add_argument('--baseline-lr',type=float)
    a=sub.add_parser('matrix');a.add_argument('--config');a.add_argument('--suite',choices=['all','proposed','baselines','ablation','lodo'],default='all');a.add_argument('--out',required=True)
    a=sub.add_parser('suite');common(a);a.add_argument('--suite',choices=['all','proposed','baselines','ablation','lodo'],default='all');a.add_argument('--start',type=int,default=0);a.add_argument('--limit',type=int)
    a=sub.add_parser('extras');a.add_argument('--run',required=True);a.add_argument('--device',default='auto');a.add_argument('--kind',choices=['all','corruption','threshold','mc'],default='all')
    a=sub.add_parser('transfer');a.add_argument('--run',required=True);a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);a.add_argument('--device',default='auto')
    a=sub.add_parser('report');a.add_argument('--root',required=True);a.add_argument('--out',required=True);a.add_argument('--allow-synthetic',action='store_true')
    a=sub.add_parser('infer');a.add_argument('--run',required=True);a.add_argument('--image',required=True);a.add_argument('--fov');a.add_argument('--out',required=True);a.add_argument('--device',default='auto');a.add_argument('--mode',choices=['deterministic','mc','full'])
    a=sub.add_parser('smoke');a.add_argument('--out',default='smoke_output');a.add_argument('--device',default='cpu');a.add_argument('--report',action='store_true')
    args=p.parse_args(argv);torch.set_num_threads(args.threads)
    if args.command=='prepare':
        d=prepare_manifest(args.root,args.out,args.manifest,not args.allow_partial);print(d.groupby('dataset').size().to_string());print('Manifest:',args.out)
    elif args.command=='splits':
        c=config(args.config);d=read_manifest(args.manifest);o=Path(args.out)
        for domain in DOMAINS:
            for mode in ['within','lodo']+(['transfer'] if domain!='DRIVE' else []):
                for f in range(5 if mode=='within' and domain!='DRIVE' else 1):
                    pp=o/mode/domain/f'fold{f}';pp.mkdir(parents=True,exist_ok=True)
                    for x,n in zip(split(d,mode,domain,f,c['fold_seed']),['train','val','test']):x.to_csv(pp/(n+'.csv'),index=False)
    elif args.command=='train':
        c=config(args.config);c.update({'seed':args.seed} if args.seed is not None else {});c.update({'baseline_lr':args.baseline_lr} if args.baseline_lr else {});run(args.manifest,args.out,c,args.model,args.ablation,args.mode,args.target,args.fold,not args.no_domain,args.device,args.resume,args.skip_profile)
    elif args.command=='matrix':
        c=config(args.config);o=Path(args.out);o.parent.mkdir(parents=True,exist_ok=True);a=pd.DataFrame(jobs(c,args.suite));a.to_csv(o,index=False);print(f'{len(a)} training jobs → {o}')
    elif args.command=='suite':execute(args.manifest,args.out,config(args.config),args.suite,args.device,args.start,args.limit,args.resume,args.skip_profile)
    elif args.command=='extras':extras(args.run,args.device,args.kind)
    elif args.command=='transfer':transfer_from_drive(args.run,args.manifest,args.out,args.device)
    elif args.command=='report':report(args.root,args.out,args.allow_synthetic)
    elif args.command=='infer':
        dev=device_of(args.device);model,ref,m=get_models(args.run,dev);c=m['config'];seed_all(c['seed']+500001);im=read_rgb(args.image);f=read_mask(args.fov) if args.fov else derive_fov(im);rgb,meta=letterbox(im,c['size']);mask,_=letterbox(f,c['size'],True);z,g=preprocess(rgb,mask,c);b={k:torch.tensor(v[None],device=dev) for k,v in dict(rgb=z,green=g,raw=rgb.transpose(2,0,1).astype('float32')/255,fov=mask[None].astype('float32')).items()};mode=args.mode or m['mode'];q=predict(model,b,c,ref,mode);out=Path(args.out);out.mkdir(parents=True,exist_ok=True);arrays={k:restore(v[0,0].cpu().numpy(),meta,k in ['region','hard'])*f for k,v in q.items() if torch.is_tensor(v)};np.savez_compressed(out/'maps.npz',**arrays);Image.fromarray(((arrays['prob']>=m['threshold'])*255).astype('uint8')).save(out/'vessel.png');
        for k,v in arrays.items():
            if k!='variance':Image.fromarray((np.clip(v,0,1)*255).astype('uint8')).save(out/f'{k}.png')
        json_save(dict(mode=mode,threshold=m['threshold'],source=args.image,warning='Research use only. Not a clinical diagnostic tool.'),out/'inference.json')
    elif args.command=='smoke':
        out=Path(args.out);out.mkdir(parents=True,exist_ok=True);mf=synthetic(out/'synthetic_data');c=config(overrides=dict(size=64,width=8,backbone='tiny_test',bottleneck_size=8,pretrained=False,workers=0,batch_size=4,epochs=1,graph_warmup=0,warmup=0,min_nodes=2,mc_passes=3,refine_epochs=1,refine_batch=16,crop_size=16,patches_per_image=8,min_component=2,soft_skeleton_iters=2,illumination_sigma=3.,synthetic=True,amp=False));manifest=out/'manifest.csv';prepare_manifest(out,manifest,mf);run(manifest,out/'runs'/'drive',c,device=args.device,skip_profile=True,resume=True)
        if args.report:report(out/'runs',out/'report',True)
        print('Synthetic smoke complete. No clinical or manuscript performance evidence.',flush=True)
if __name__=='__main__':main()
