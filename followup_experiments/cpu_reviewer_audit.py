"""No GPU: audit the historical cluster, archived replications and new references."""
import argparse,json
import pandas as pd
from common import *
from extension_utils import load_plan,reference_eps

def audit():
 X,y,names,device=load_inputs();z=load_plan();te=z['original_test'];ix=np.load(ROOT/'inputs/a26_flip_sets.npz',allow_pickle=False)['rf_seed11__vulnerable'];cluster=te[ix];g=group(z['orig_ids'],z['orig_mask']);gl=group(z['long_ids'],z['long_mask']);assert len(cluster)==300 and (y[cluster]==1).all();df=pd.read_csv(ROOT/'inputs/split_provenance.csv');test=df[df.split=='test'].sort_values('split_index').iloc[ix];e=ROOT/'historical_evidence';a16=json.loads((e/'session1_main__a16_result.json').read_text());a20=json.loads((e/'session_width_control__a20_result.json').read_text());cic=[r for r in a16['rows'] if r['arm']=='B'];cic_asr=a16['verdicts']['B']['surrogate_evasion'];assert len(cic)==10 and all(r['evasion']==0 for r in cic)
 o={'historical_cluster':{'rows':len(ix),'devices':len(set(device[cluster])),'distinct_full_float32_vectors':len(np.unique(X[cluster],axis=0)),'distinct_first40':len(np.unique(X[cluster,:40],axis=0)),'distinct_128_inputs':len(set(g[cluster])),'distinct_512_inputs':len(set(gl[cluster])),'occurrences_by_split':{s:int(np.isin(g[z['original_'+s]],g[cluster]).sum()) for s in ['train','val','test']}},'representation':{'original_test_unique':len(set(g[te])),'long_test_unique':len(set(gl[te])),'long_token_length_min':int(z['long_mask'].sum(1).min()),'long_token_length_max':int(z['long_mask'].sum(1).max()),'long_token_length_mean':float(z['long_mask'].sum(1).mean())},'reference_conditions':{},'cic_replication':{'runs':len(cic),'zero_evasion_runs':sum(r['evasion']==0 for r in cic),'surrogate_asr':cic_asr,'status':'INCONCLUSIVE: historical surrogate too weak; original feature matrices unavailable; no new paid replication authorized'},'seven_feature_control':{'verdict':a20['verdict'],'per_model':a20['per_model']},'environment':{p.name:json.loads(p.read_text()) for p in sorted(e.glob('*environment.json'))}}
 for t in ['historical_full','historical_window','group_full','group_window']:
  for ep in reference_eps(t):
   k=f'{t}_{ep:.2f}';rec={}
   for name,suffix,base in [('128','','orig'),('512','_long','long')]:
    ii,mm=z[k+suffix+'_ids'],z[k+suffix+'_mask'];changed=np.any(ii!=z[base+'_ids'][te],1)|np.any(mm!=z[base+'_mask'][te],1);rec[name]={'cluster_changed':int(changed[ix].sum()),'cluster_attacked_groups':len(np.unique(group(ii[ix],mm[ix]))),'all_changed':int(changed.sum())}
   o['reference_conditions'][k]=rec
 return o
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args();r=audit();print(json.dumps(r,indent=2,allow_nan=False));
 if a.output:atomic_json(a.output,r)
