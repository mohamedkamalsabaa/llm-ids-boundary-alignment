"""Explicit stages for the paid RTX 4090 follow-up; no automatic downloads or training."""
import argparse,sys,subprocess,os
from pathlib import Path
from common import ROOT
STAGES={
 'original_smoke':['--smoke'],
 'historical7':['--arm','original','--seeds','7','--adapter-dir',str(ROOT/'historical_adapters/seed_7')],
 'historical88':['--arm','original','--seeds','88','--adapter-dir',str(ROOT/'historical_adapters/seed_88')],
 'pilot':['--pilot','--ack-weak-surrogate'],
 'paired':['--paired','--seeds','all','--ack-weak-surrogate'],
 'matched':['--arm','matched','--seeds','stable','--ack-weak-surrogate'],
 'context_smoke':['--arm','context512','--smoke'],
 'context':['--arm','context512','--seeds','all'],
 'fp16_smoke':['--arm','fp16','--smoke'],
 'fp16':['--arm','fp16','--seeds','stable'],
 'alternative':['--arm','alternative','--seeds','all','--ack-weak-surrogate'],
 'device':['--arm','device','--seeds','all','--ack-weak-surrogate','--allow-device-clean-study'],
}
SMOKES={'original_smoke','context_smoke','fp16_smoke'};SINGLES=SMOKES|{'historical7','historical88'}

def command(stage,model,out,session,max_runs=2,confirm=False,drift=False):
 if stage=='check_model':
  c=[sys.executable,'run.py','--check','--model-dir',str(model)]
 elif stage=='summary':return [sys.executable,'summarize.py','--out',str(out),'--session',session]
 elif stage in STAGES:
  if not confirm:raise ValueError('Explicit --confirm-paid required for GPU stages')
  if not isinstance(max_runs,int) or max_runs<1:raise ValueError('Positive integer run cap required')
  if stage=='pilot' and max_runs>4:raise ValueError('Pilot cap is four')
  c=[sys.executable,'run.py','--model-dir',str(model),'--out',str(out),'--session',session,'--confirm-paid','--resume','--max-runs',str(1 if stage in SINGLES else max_runs),*STAGES[stage]]
 else:raise ValueError('Unknown stage: '+stage)
 if drift:c.append('--allow-version-drift')
 return c

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['check_model','summary',*STAGES],required=True);p.add_argument('--model',type=Path,default=Path('/workspace/models/llama-3.2-1b-instruct'));p.add_argument('--out',type=Path,default=Path('/workspace/ids4090_results'));p.add_argument('--session',default='rtx4090_final');p.add_argument('--max-runs',type=int,default=2);p.add_argument('--confirm-paid',action='store_true');p.add_argument('--allow-version-drift',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args();c=command(a.stage,a.model,a.out,a.session,a.max_runs,a.confirm_paid,a.allow_version_drift);print(c,flush=True)
 if not a.dry_run:subprocess.run(c,cwd=ROOT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
if __name__=='__main__':main()
