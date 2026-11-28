"""Generate measured-only tables, per-seed statistics and 600-dpi figures.
Missing runs stay missing; no manuscript result values are embedded.
"""
from pathlib import Path
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests
from .metrics import summary,paired
from .utils import json_save
from .baselines import LRS
METRICS=['accuracy','sensitivity','specificity','precision','f1','dice','iou','roc_auc','pr_auc','cldice','centreline_dice','connectivity','bifurcation','endpoint_error','isolated_components','ece','ece_before','ece_after','uncertainty_error','aurc','hard_dice_before','hard_dice_after','hard_cldice_before','hard_cldice_after','refined_area','patch_count']
KEYS=['experiment','target','model','ablation','alignment']

def scan(root,allow_synthetic=False):
    records=[];runs=[]
    for p in sorted(Path(root).rglob('run.json')):
        m=json.loads(p.read_text());f=p.parent/'test/image_metrics.csv'
        if m.get('status')!='complete' or not f.exists() or (m.get('synthetic') and not allow_synthetic):continue
        d=pd.read_csv(f,dtype={'image_id':str,'subject_id':str});d['fold']=m['fold'];d['model']=m['model'];d['ablation']=m['ablation'];d['experiment']=m['experiment'];d['target']=m['target'];d['alignment']=bool(m['domains']>1);d['run_dir']=str(p.parent);records.append(d);runs.append((p.parent,m))
    if not records:raise ValueError('No completed eligible runs. Use --allow-synthetic only for testing.')
    return pd.concat(records,ignore_index=True),runs

def group_seed(df,metrics,keys=KEYS):
    # Prevent incomplete CV from being mistaken for full seed replication.
    data=[]
    for k,x in df.groupby(keys+['seed'],dropna=False):
        expected=5 if x.experiment.iloc[0]=='within' and x.target.iloc[0]!='DRIVE' else 1
        if x.fold.nunique()!=expected:continue
        if x.duplicated(['dataset','image_id']).any():raise ValueError(f'Duplicate OOF predictions: {k}')
        data.append(dict(zip(keys+['seed'],k),**{col:x[col].mean() for col in metrics if col in x}))
    return pd.DataFrame(data)

def aggregate(seed,metrics,keys=KEYS):
    rows=[]
    if seed.empty:return pd.DataFrame()
    for k,g in seed.groupby(keys,dropna=False):
        for col in metrics:
            if col in g:rows.append(dict(zip(keys,k),metric=col,**summary(g[col])))
    return pd.DataFrame(rows)

def savefig(fig,p):
    fig.tight_layout();fig.savefig(p,dpi=600,bbox_inches='tight');plt.close(fig)
def bars(df,group,metrics,p,ylabel='Score'):
    if df.empty:return
    fig,ax=plt.subplots(figsize=(8,4.4));groups=list(dict.fromkeys(df[group]));x=np.arange(len(groups));w=.8/max(1,len(metrics));drawn=False
    for j,met in enumerate(metrics):
        q=df[df.metric==met].drop_duplicates(group).set_index(group).reindex(groups);a=q['mean'].to_numpy(float);sd=q['sd'].fillna(0).to_numpy(float)
        if not np.isfinite(a).any():continue
        ax.bar(x+(j-(len(metrics)-1)/2)*w,a,w,yerr=sd,capsize=3,label=met.replace('_',' ').title());drawn=True
    if not drawn:plt.close(fig);return
    ax.set_xticks(x,groups,rotation=25,ha='right');ax.set_ylabel(ylabel);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);savefig(fig,p)
def lineplot(df,x,metrics,p):
    if df.empty:return
    fig,ax=plt.subplots(figsize=(8,4.4));groups=sorted(df[x].unique());drawn=False
    for metric in metrics:
        q=df[df.metric==metric].drop_duplicates(x).set_index(x).reindex(groups)
        if q['mean'].notna().any():ax.errorbar(groups,q['mean'],yerr=q['sd'].fillna(0),marker='o',capsize=3,label=metric);drawn=True
    if not drawn:plt.close(fig);return
    ax.set_xlabel(x.replace('_',' ').title());ax.set_ylabel('Score');ax.legend();ax.grid(alpha=.2);savefig(fig,p)

def panel(pred,p,other=None,kind='overview'):
    d=np.load(pred);gt=d['gt'].astype(bool);b=d['binary'].astype(bool);raw=d['raw'];f=d['fov'].astype(bool);error=np.zeros((*b.shape,3),float);error[b&gt]=[0,.8,0];error[b&~gt&f]=[1,0,0];error[~b&gt&f]=[0,.3,1];u=d['uncertainty'] if 'uncertainty' in d else None
    if kind=='overview':xs=[(raw,'Fundus',None),(gt,'Reference','gray')];
    elif kind=='refinement':
        if 'before' not in d:return
        xs=[(raw,'Fundus',None),(gt,'Reference','gray'),(d['before']>=float(d['threshold']),'Before','gray'),(u,'Uncertainty','magma'),(b,'After','gray'),(error,'Error',None)]
        if 'hard' in d and d['hard'].any():
            ys,zs=np.where(d['hard']>0);k=64;y=max(0,min(gt.shape[0]-k,int(np.median(ys))-k//2));z=max(0,min(gt.shape[1]-k,int(np.median(zs))-k//2));xs=[(a[y:y+k,z:z+k],n,c) for a,n,c in xs]
    elif kind=='failure':
        bad=(b!=gt)&f;ys,zs=np.where(bad);k=64;y=max(0,min(gt.shape[0]-k,int(np.median(ys) if len(ys) else gt.shape[0]/2)-k//2));z=max(0,min(gt.shape[1]-k,int(np.median(zs) if len(zs) else gt.shape[1]/2)-k//2));xs=[(raw,'Fundus',None),(gt,'Reference','gray'),(b,'Prediction','gray'),(error,'Error',None)]+([(u,'Uncertainty','magma')] if u is not None else [])+[(error[y:y+k,z:z+k],'Error zoom',None)]
    elif kind=='data':xs=[(raw,'Fundus',None),(gt,'Reference','gray')]
    else:return
    if kind=='overview':
        if other is not None and Path(other).exists():xs.append((np.load(other)['binary'],'Baseline','gray'))
        xs.append((b,'Prediction','gray'))
        if u is not None:xs.append((u,'Uncertainty','magma'))
    fig,axs=plt.subplots(1,len(xs),figsize=(2.4*len(xs),2.8),squeeze=False)
    for ax,(a,n,cmap) in zip(axs[0],xs):ax.imshow(a,cmap=cmap,vmin=0,vmax=1);ax.set_xlabel(n);ax.set_xticks([]);ax.set_yticks([])
    savefig(fig,p)

def stats_tables(df,output):
    results=[];d=df[(df.experiment=='within')];
    for target in d.target.unique():
        sub=d[d.target==target];a=sub[(sub.model=='topovesselnet')&(sub.ablation=='A09')];
        for base in ['resunetpp','tffm','ugir']:
            b=sub[sub.model==base]
            for metric in ['dice','cldice']:
                # Common seed/image pairs, then average seeds, then cluster by subject.
                x=a.merge(b,on=['dataset','image_id','subject_id','seed'],suffixes=('_a','_b'));cols=[metric+'_a',metric+'_b'];
                if x.empty:continue
                x=x.groupby(['dataset','subject_id','image_id'])[cols].mean().groupby(['dataset','subject_id']).mean();res=paired(x[cols[0]],x[cols[1]]);results.append(dict(family='baseline',target=target,comparison=f'TopoVesselNet vs {base}',metric=metric,delta=float((x[cols[0]]-x[cols[1]]).mean()),**res))
    a=df[(df.experiment.isin(['within','ablation']))&(df.target=='DRIVE')&(df.model=='topovesselnet')];pairs=[(f'A{i:02}',f'A{i+1:02}') for i in range(1,9)]+[('A01','A09')]
    for p,q in pairs:
        for metric in ['dice','cldice']:
            x=a[a.ablation==q].merge(a[a.ablation==p],on=['dataset','image_id','subject_id','seed'],suffixes=('_a','_b'));cols=[metric+'_a',metric+'_b'];
            if x.empty:continue
            x=x.groupby('image_id')[cols].mean();results.append(dict(family='ablation',target='DRIVE',comparison=f'{p} -> {q}',metric=metric,delta=float((x[cols[0]]-x[cols[1]]).mean()),**paired(x[cols[0]],x[cols[1]])))
    a=df[df.experiment=='lodo']
    for target in a.target.unique():
        b=a[a.target==target]
        for metric in ['dice','cldice']:
            x=b[b.alignment].merge(b[~b.alignment],on=['dataset','image_id','subject_id','seed'],suffixes=('_a','_b'));cols=[metric+'_a',metric+'_b'];
            if x.empty:continue
            x=x.groupby(['subject_id','image_id'])[cols].mean().groupby('subject_id').mean();results.append(dict(family='domain',target=target,comparison='Alignment vs no alignment',metric=metric,delta=float((x[cols[0]]-x[cols[1]]).mean()),**paired(x[cols[0]],x[cols[1]])))
    p=pd.DataFrame(results)
    if not p.empty:
        for _,g in p.groupby('family'):p.loc[g.index,'p_holm']=multipletests(g.p,method='holm')[1]
    p.to_csv(output/'paired_statistics.csv',index=False)
    if not p.empty:
        p[p.family=='ablation'].to_csv(output/'table08a_ablation_tests.csv',index=False)
        p[p.family=='baseline'].to_csv(output/'table14_baseline_tests.csv',index=False)
        p[p.family=='domain'].to_csv(output/'table09a_alignment_tests.csv',index=False)

def report(root,out,allow_synthetic=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);fig=out/'figures';fig.mkdir(exist_ok=True);df,runs=scan(root,allow_synthetic);df.to_csv(out/'all_image_metrics.csv',index=False);seed=group_seed(df,METRICS);seed.to_csv(out/'per_seed.csv',index=False);ag=aggregate(seed,METRICS);ag.to_csv(out/'summary_long.csv',index=False)
    if ag.empty:raise ValueError('No complete fold sets for aggregation; per-image CSV is available.')
    ag['mean_sd']=ag.apply(lambda r:f'{r["mean"]:.4f} ± {r["sd"]:.4f}' if np.isfinite(r['sd']) else f'{r["mean"]:.4f} (one seed)',axis=1)
    def table(x,cols,name):
        a=x[x.metric.isin(cols)];a.to_csv(out/(name+'_long.csv'),index=False)
        if not a.empty:a.pivot_table(index=KEYS,columns='metric',values='mean_sd',aggfunc='first').to_csv(out/(name+'.csv'))
    within=ag[(ag.experiment=='within')&(ag.model=='topovesselnet')&(ag.ablation=='A09')];base=ag[(ag.experiment=='within')&((ag.model!='topovesselnet')|(ag.ablation=='A09'))];abl=ag[(ag.experiment.isin(['within','ablation']))&(ag.target=='DRIVE')&(ag.model=='topovesselnet')];cross=ag[ag.experiment.isin(['transfer','lodo'])]
    table(within,METRICS[:9],'table05_segmentation');table(base,['dice','cldice','pr_auc'],'table06_baselines');table(within,METRICS[9:15],'table07_topology');table(abl,['dice','cldice','sensitivity','pr_auc','connectivity','ece'],'table08_ablation');table(cross,['dice','f1','pr_auc','cldice','connectivity'],'table09_transfer');table(cross[cross.experiment=='lodo'],['dice','cldice'],'table09a_alignment');table(within,METRICS[15:25],'table11_uncertainty');stats_tables(df,out)
    seed[(seed.target=='DRIVE') & (seed.model.isin(['topovesselnet','resunetpp'])) & (seed.ablation=='A09')].to_csv(out/'table08b_per_run.csv',index=False)
    bars(within,'target',['dice','f1','pr_auc'],fig/'fig07_segmentation.png');bars(within,'target',['cldice','centreline_dice','connectivity','bifurcation'],fig/'fig09_topology.png');bars(within,'target',['endpoint_error','isolated_components'],fig/'fig10_structural_errors.png');lineplot(abl,'ablation',['dice','cldice','connectivity'],fig/'fig11_ablation.png');bars(within,'target',['ece_before','ece_after','hard_dice_before','hard_dice_after'],fig/'fig13_refinement.png');bars(within,'target',['aurc','refined_area'],fig/'fig14_selective.png')
    for d in base.target.unique():bars(base[base.target==d],'model',['dice','cldice','pr_auc'],fig/f'fig08_{d}.png')
    extra=[];cal=[];profiles=[];hist=[];curves={};observers=[]
    for path,m in runs:
        p=path/'profile.json';
        if p.exists():profiles.append(dict(target=m['target'],model=m['model'],ablation=m['ablation'],seed=m['config']['seed'],fold=m['fold'],**json.loads(p.read_text())))
        p=path/'stage1_history.csv'
        if p.exists():hist.append(dict(target=m['target'],model=m['model'],ablation=m['ablation'],seed=m['config']['seed'],fold=m['fold'],stop_epoch=len(pd.read_csv(p)),lr=m['config'].get('baseline_lr') or LRS.get(m['model'],m['config']['lr'])))
        if m['model']=='topovesselnet' and m['ablation']=='A09' and m['experiment']=='within':
            p=path/'test/calibre.csv'
            if p.exists():a=pd.read_csv(p);cal.append(a.assign(fold=m['fold']))
            p=path/'test/observer_agreement.csv'
            if p.exists():observers.append(pd.read_csv(p).assign(fold=m['fold']))
            p=path/'test/curves.json'
            if p.exists():
                for r in json.loads(p.read_text()):
                    if 'coverage' in r:curves.setdefault(m['target'],[]).append((r['coverage'],r['risk']))
            for p in (path/'extras').rglob('image_metrics.csv'):
                rel=str(p.parent.relative_to(path/'extras'));a=pd.read_csv(p);a['setting']=rel;a['target']=m['target'];a['fold']=m['fold'];extra.append(a)
    statfile=out/'table14_baseline_tests.csv'
    if statfile.exists():
        st=pd.read_csv(statfile);st=st[st.comparison=='TopoVesselNet vs resunetpp']
        if not st.empty:
            f,axes=plt.subplots(1,2,figsize=(10,4));targets=list(st.target.unique());xx=np.arange(len(targets));w=.34
            for ax,col,label in [(axes[0],'delta','Absolute score gain'),(axes[1],'effect','Rank-biserial correlation')]:
                for j,met in enumerate(['dice','cldice']):
                    q=st[st.metric==met].set_index('target').reindex(targets);ax.bar(xx+(j-.5)*w,q[col],w,label=met)
                ax.set_xticks(xx,targets,rotation=20,ha='right');ax.set_ylabel(label);ax.axhline(0,color='gray',linewidth=.8);ax.legend();ax.grid(axis='y',alpha=.2)
            savefig(f,fig/'fig20_statistical_validation.png')
    pd.DataFrame(profiles).to_csv(out/'table13_profile_runs.csv',index=False);pd.DataFrame(hist).to_csv(out/'table06a_training_runs.csv',index=False)
    if profiles:
        pp=pd.DataFrame(profiles);pc=[k for k in pp if k.endswith('_ms') or k.endswith('_gb') or k.endswith('parameters') or k.endswith('gflops')];ps=pp.groupby(['target','model','ablation'])[pc].mean(numeric_only=True);ps.to_csv(out/'table13_profile_summary.csv');ps.reset_index().plot(x='model',y=[k for k in ['deterministic_ms','full_ms'] if k in ps],kind='bar',figsize=(9,4));plt.ylabel('Inference (ms/image)');savefig(plt.gcf(),fig/'fig19_latency.png')
    if cal:
        cc=pd.concat(cal,ignore_index=True);cs=cc.groupby(['seed','calibre'])[['sensitivity','dice','centreline_dice','missed_vessel_rate']].mean().reset_index();ca=aggregate(cs,['sensitivity','dice','centreline_dice','missed_vessel_rate'],['calibre']);ca.to_csv(out/'table12_calibre.csv',index=False);bars(ca,'calibre',['sensitivity','dice','centreline_dice'],fig/'fig15_calibre.png')
    if observers:pd.concat(observers).to_csv(out/'observer_agreement.csv',index=False)
    if curves:
        f,a=plt.subplots(figsize=(6,4));xs=np.linspace(.01,1,100)
        for d,arr in curves.items():a.plot(xs,np.mean([np.interp(xs,x,y) for x,y in arr],axis=0),label=d)
        a.set_xlabel('Retained coverage');a.set_ylabel('Risk');a.legend();savefig(f,fig/'fig14_risk_coverage.png')
    if extra:
        e=pd.concat(extra,ignore_index=True);e.to_csv(out/'extra_image_metrics.csv',index=False);complete=[]
        for _,g in e.groupby(['target','setting','seed']):
            if g.fold.nunique()==(1 if g.target.iloc[0]=='DRIVE' else 5):complete.append(g)
        e=pd.concat(complete,ignore_index=True) if complete else e.iloc[:0];es=e.groupby(['target','setting','seed'])[['dice','cldice','refined_area'] if 'refined_area' in e else ['dice','cldice']].mean().reset_index();ea=aggregate(es,['dice','cldice','refined_area'],['target','setting']);ea.to_csv(out/'tables10_11a_extras.csv',index=False)
        for d in (ea.target.unique() if 'target' in ea else []):bars(ea[(ea.target==d)&ea.setting.str.startswith('corruption')],'setting',['dice'],fig/f'fig12_{d}.png')
        # Relative degradation based on measured clean score and three corruption levels.
        cr=es[es.setting.str.startswith('corruption')].copy()
        if not cr.empty:
            cr['corruption']=cr.setting.str.split('/').str[1];cr['severity']=cr.setting.str.split('/').str[2];clean=seed[(seed.model=='topovesselnet')&(seed.ablation=='A09')&(seed.experiment=='within')][['target','seed','dice']].rename(columns={'dice':'clean_dice'});cr=cr.merge(clean,on=['target','seed']);cr['relative_degradation']=100*(cr.clean_dice-cr.dice)/cr.clean_dice;cr.to_csv(out/'table10_corruption_severity.csv',index=False)
    # Select actual examples and worst measured failure per dataset, not fabricated overlays.
    for d in within.target.unique():
        x=df[(df.target==d)&(df.experiment=='within')&(df.model=='topovesselnet')&(df.ablation=='A09')].sort_values('dice');
        if x.empty:continue
        for tag,r in [('representative',x.iloc[len(x)//2]),('failure',x.iloc[0])]:
            p=Path(r.run_dir)/'test/predictions'/f'{r.dataset}_{r.image_id}.npz'
            if not p.exists():continue
            q=df[(df.target==d)&(df.image_id==r.image_id)&(df.seed==r.seed)&(df.fold==r.fold)&(df.model=='resunetpp')];other=Path(q.iloc[0].run_dir)/'test/predictions'/p.name if not q.empty else None
            panel(p,fig/(f'fig16_{d}.png' if tag=='representative' else f'fig18_{d}.png'),other,'overview' if tag=='representative' else 'failure');
            if tag=='representative':panel(p,fig/f'fig17_{d}.png',kind='refinement');panel(p,fig/f'data_{d}.png',kind='data')
    json_save({'runs':len(runs),'complete_seed_groups':len(seed),'synthetic_included':allow_synthetic,'note':'Partial result suites may omit tables. Single-seed groups have no SD or CI. No manuscript values are hardcoded.'},out/'report_status.json')
