"""Compare completed matched seeds across environments, without causal attribution."""
import argparse,json
from pathlib import Path
import pandas as pd,numpy as np
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--first',required=True);p.add_argument('--second',required=True);p.add_argument('--arm',choices=ARMS,default='group');a=p.parse_args();rows=[]
 def load(session,seed):
  r=a.out/session/'training'/a.arm/f'seed_{seed}';f=r/'DONE.json'
  if not f.exists():return None
  d=json.loads(f.read_text());assert all(sha(r/k)==v for k,v in d['files'].items());return d['config'],json.loads((r/'metrics.json').read_text()),np.load(r/'predictions.npz',allow_pickle=False)
 for seed in STABLE:
  x=load(a.first,seed);y=load(a.second,seed)
  if x is None or y is None:continue
  c1,m1,z1=x;c2,m2,z2=y
  if any(c1[k]!=c2[k] for k in ['base_sha256','plan_sha256','recipe','package_sha256','arm','seed']):raise RuntimeError('Not a matched environment comparison')
  if not np.array_equal(z1['test_pool_index'],z2['test_pool_index']):raise RuntimeError('Different test rows')
  for key in sorted(set(m1['attacks'])&set(m2['attacks'])):
   rows.append({'seed':seed,'condition':key,'environment_identical':c1['environment']==c2['environment'],'first_asr':m1['attacks'][key]['all']['row_asr'],'second_asr':m2['attacks'][key]['all']['row_asr'],'first_clean_acc':m1['clean']['all']['clean_acc'],'second_clean_acc':m2['clean']['all']['clean_acc'],'clean_agreement':float((z1['clean_prediction']==z2['clean_prediction']).mean()),'attacked_agreement':float((z1[key+'_prediction']==z2[key+'_prediction']).mean())})
 if not rows:raise SystemExit('No completed matched seeds.')
 path=a.out/f'compare_{a.first}_{a.second}_{a.arm}.csv';pd.DataFrame(rows).to_csv(path,index=False);print(path)
if __name__=='__main__':main()
