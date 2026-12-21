"""Summarize only checksum-verified complete runs; never infer missing values."""
import argparse,itertools,json
import numpy as np,pandas as pd
from common import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--session',required=True);a=p.parse_args();base=a.out/a.session;rows=[];runs={}
 for done in sorted(list(base.glob('training/*/seed_*/DONE.json'))+list(base.glob('adapter_eval/*/seed_*/DONE.json'))):
  d=json.loads(done.read_text());run=done.parent
  if any(sha(run/k)!=h for k,h in d['files'].items()):raise RuntimeError(f'Corrupt result {run}')
  m=json.loads((run/'metrics.json').read_text());z=np.load(run/'predictions.npz',allow_pickle=False);arm=m['arm'];seed=m['seed'];mode=d['config']['mode'];
  if mode=='training':runs[(arm,seed)]=(m,z,d['config'])
  for test,metric in [('clean',m['clean'])]+list(m['attacks'].items()):
   for subgroup,stats in metric.items():
    if isinstance(stats,dict):rows.append(dict(mode=mode,arm=arm,seed=seed,test=test,subgroup=subgroup,**stats))
 if not rows:raise SystemExit('No checksum-verified completed research runs in this session.')
 df=pd.DataFrame(rows);df.to_csv(base/'metrics_all.csv',index=False);cols=['clean_acc','clean_malicious_recall','row_asr','group_any_asr','group_mean_asr','clean_group_macro_accuracy'];summ=df.groupby(['mode','arm','test','subgroup'])[cols].agg(['count','mean','std','min','max']);summ.to_csv(base/'summary_by_arm.csv');pairs=[]
 for a1,a2 in [('group','matched'),('group','alternative'),('group','original'),('original','context512'),('original','fp16')]:
  for seed in SEEDS:
   if (a1,seed) not in runs or (a2,seed) not in runs:continue
   m1,z1,cfg1=runs[a1,seed];m2,z2,cfg2=runs[a2,seed]
   if any(cfg1[k]!=cfg2[k] for k in ['environment','base_sha256','plan_sha256','extension_sha256','recipe','package_sha256']):raise RuntimeError('Paired arm environments or model/plan differ; use separate sessions')
   if not np.array_equal(z1['test_pool_index'],z2['test_pool_index']):continue
   for test in sorted(set(m1['attacks'])&set(m2['attacks'])):
    s1=m1['attacks'][test]['all'];s2=m2['attacks'][test]['all'];p1=z1[test+'_prediction'];p2=z2[test+'_prediction'];y=z1['y'];c1=z1['clean_prediction'];c2=z2['clean_prediction'];common=(y==1)&(c1==1)&(c2==1)
    pairs.append(dict(arm_1=a1,arm_2=a2,seed=seed,test=test,clean_agreement=float((c1==c2).mean()),attacked_agreement=float((p1==p2).mean()),common_eligible=int(common.sum()),arm1_common_asr=ratio(int((common&(p1==0)).sum()),int(common.sum())),arm2_common_asr=ratio(int((common&(p2==0)).sum()),int(common.sum())),arm1_row_asr=s1['row_asr'],arm2_row_asr=s2['row_asr']))
 pd.DataFrame(pairs).to_csv(base/'paired_comparisons.csv',index=False);counts={k:sum(arm==k for arm,seed in runs) for k in ARMS};atomic_json(base/'coverage.json',{'completed':counts,'planned':{'group':10,'alternative':10,'matched':6,'device':10,'original':10,'context512':10,'fp16':6},'pilot_expected':{'original':[7,999],'group':[7,999]},'pilot_complete':all((arm,seed) in runs for arm in ['original','group'] for seed in [7,999]),'note':'Device arm is optional clean-generalization only when surrogate guard fails. Do not treat pilot or partial sweeps as complete. No independence-based significance inferred.'});print(counts)
if __name__=='__main__':main()
