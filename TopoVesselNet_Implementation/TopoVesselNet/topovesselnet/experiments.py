"""Experiment matrix, cross-domain transfer, corruption and threshold sensitivity."""
from pathlib import Path
import json, csv, time
import pandas as pd, numpy as np, torch
from .data import DOMAINS,read_manifest,split,loader
from .baselines import NAMES
from .utils import device_of,json_save,batch_to,seed_all
from .engine import run,get_models,evaluate_split,predict,validation_threshold


def jobs(c,suite='all'):
    result=[]
    def add(category,name,target,seed,fold=0,ab='A09',mode='within',domain=True):
        key=f'{category}/{name}_{ab}/{target}/fold{fold}/seed{seed}'+('_noalign' if mode=='lodo' and not domain else '')
        result.append(dict(category=category,model=name,target=target,seed=seed,fold=fold,ablation=ab,mode=mode,domain=domain,path=key))
    for d in DOMAINS:
        for f in range(1 if d=='DRIVE' else 5):
            for s in c['seeds']:
                if suite in ('all','proposed'):add('within','topovesselnet',d,s,f)
                if suite in ('all','baselines'):
                    for name in NAMES:add('within',name,d,s,f)
    if suite in ('all','ablation'):
        for s in c['seeds']:
            for i in range(1,9):add('ablation','topovesselnet','DRIVE',s,ab=f'A{i:02}')
    if suite in ('all','lodo'):
        for d in DOMAINS:
            for s in c['seeds']:
                for dom in [True,False]:add('lodo','topovesselnet',d,s,mode='lodo',domain=dom)
    return result

def execute(manifest,output,c,suite,device='auto',start=0,limit=None,resume=True,skip_profile=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);matrix=jobs(c,suite);pd.DataFrame(matrix).to_csv(output/f'jobs_{suite}.csv',index=False)
    for j in matrix[start:None if limit is None else start+limit]:
        cc=dict(c,seed=j['seed']);print('JOB',j['path'],flush=True);run(manifest,output/j['path'],cc,j['model'],j['ablation'],j['mode'],j['target'],j['fold'],j['domain'],device,resume,skip_profile)

def transfer_from_drive(run_dir,manifest,output,device='auto'):
    dev=device_of(device);model,ref,meta=get_models(run_dir,dev);c=meta['config'];df=read_manifest(manifest)
    if meta['target']!='DRIVE' or meta['experiment']!='within' or meta['model']!='topovesselnet' or meta['ablation']!='A09':raise ValueError('Need full within-DRIVE model')
    for d in ['STARE','CHASE_DB1']:
        te=df[df.dataset==d];out=Path(output)/d;out.mkdir(parents=True,exist_ok=True);evaluate_split(model,ref,te,c,dev,meta['threshold'],meta['mode'],out/'test');json_save(dict(meta,target=d,experiment='transfer',status='complete',source_run=str(run_dir)),out/'run.json')

def extras(run_dir,device='auto',kind='all'):
    run_dir=Path(run_dir);dev=device_of(device);model,ref,m=get_models(run_dir,dev);c=m['config'];df=pd.read_csv(run_dir/'test_split.csv',dtype=str,keep_default_na=False);va=pd.read_csv(run_dir/'val_split.csv',dtype=str,keep_default_na=False);thr=m['threshold'];out=run_dir/'extras';out.mkdir(exist_ok=True)
    if kind in ('all','corruption'):
        for name in ['noise','blur','gamma','contrast','illumination','jpeg']:
            for sev in [1,2,3]:evaluate_split(model,ref,df,c,dev,thr,m['mode'],out/'corruption'/name/str(sev),False,(name,sev))
    if kind in ('all','threshold'):
        if ref is None:raise ValueError('Threshold experiment needs full model')
        # Keep the vessel decision threshold fixed. Sweep only uncertainty selection; log validation too.
        for subset,rows in [('val',va),('test',df)]:
            evaluate_split(model,None,rows,c,dev,thr,'mc',out/'threshold'/subset/'none',False)
            for tau in [.10,.15,.20,.25]:evaluate_split(model,ref,rows,c,dev,thr,'full',out/'threshold'/subset/f'{tau:.2f}',False,tau=tau)
            evaluate_split(model,ref,rows,c,dev,thr,'full',out/'threshold'/subset/'raw_0.0045',False,raw_tau=.0045)
    if kind in ('all','mc') and ref is not None:
        for im in ['deterministic','mc']:evaluate_split(model,None,df,c,dev,thr,im,out/'mc_comparison'/im,False)
