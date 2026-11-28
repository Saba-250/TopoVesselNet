"""Run transfer and additional experiments on completed within-dataset full models."""
import argparse,json
from pathlib import Path
from topovesselnet.experiments import extras,transfer_from_drive
from topovesselnet.report import report
from topovesselnet.utils import json_save
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--device',default='auto');p.add_argument('--report-out',default='reports');p.add_argument('--skip-extras',action='store_true');p.add_argument('--skip-transfer',action='store_true');p.add_argument('--allow-synthetic',action='store_true');a=p.parse_args();torch.set_num_threads(4);root=Path(a.root)
    for f in sorted(root.rglob('run.json')):
        m=json.loads(f.read_text())
        if m.get('status')!='complete' or m['model']!='topovesselnet' or m['ablation']!='A09' or m['experiment']!='within' or (m.get('synthetic') and not a.allow_synthetic):continue
        if m['target']=='DRIVE' and not a.skip_transfer:
            dest=root/'transfer'/f'seed{m["config"]["seed"]}'
            if not all((dest/d/'run.json').exists() for d in ['STARE','CHASE_DB1']):transfer_from_drive(f.parent,a.manifest,dest,a.device)
        if not a.skip_extras:
            # Corruption analysis specified only on DRIVE. Threshold and MC comparison across all.
            for kind in (['corruption','threshold','mc'] if m['target']=='DRIVE' else ['threshold','mc']):
                marker=f.parent/'extras'/f'{kind}_done.json'
                if not marker.exists():extras(f.parent,a.device,kind);json_save({'completed':True},marker)
    report(root,a.report_out,a.allow_synthetic)
if __name__=='__main__':main()
