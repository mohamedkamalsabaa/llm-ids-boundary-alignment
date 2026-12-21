"""Shared, CPU-only utilities for the N-BaIoT follow-up."""
import hashlib,json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
SEEDS=[42,2024,31337,7,123,555,999,1337,20250,88]
STABLE=[7,999,42,1337,31337,20250]
EPS=[.01,.05,.10]
ARMS={'group':'group','alternative':'group','matched':'matched','device':'device','original':'original','context512':'original','fp16':'original'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def save_npz(p,**arrays):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**arrays);os.replace(t,p)
def group(ids,mask):
 if ids.shape!=mask.shape or ids.ndim!=2:raise ValueError('bad tokens')
 return np.unique(np.concatenate((ids,mask),axis=1),axis=0,return_inverse=True)[1]
def components(*groups):
 p=np.arange(len(groups[0]))
 def root(i):
  while p[i]!=i:p[i]=p[p[i]];i=p[i]
  return i
 for g in groups:
  first={}
  for i,k in enumerate(g):
   if k in first:p[root(i)]=root(first[k])
   else:first[k]=i
 return np.unique([root(i) for i in range(len(p))],return_inverse=True)[1]
def prompts(X,names,order):
 return ['Classify IoT network traffic as Normal or Anomaly. Network features: '+', '.join(f'{names[j]}={r[j]:.3f}' for j in order) for r in X]
def load_inputs():
 import pandas as pd
 p=ROOT/'inputs';z=np.load(p/'verified_split.npz',allow_pickle=False)
 X=np.concatenate([z['X_'+s] for s in ['train','val','test']]);y=np.concatenate([z['y_'+s] for s in ['train','val','test']]);names=z['feature_names']
 df=pd.read_csv(p/'split_provenance.csv');parts=[df[df.split==s].sort_values('split_index') for s in ['train','validation','test']]; df=pd.concat(parts,ignore_index=True)
 if X.shape!=(10000,115) or not np.isfinite(X).all() or not np.array_equal(y,df.label.to_numpy()) or len(df[['source_csv','source_row_zero_based']].drop_duplicates())!=len(y):raise ValueError('Source provenance mismatch')
 for part,n in zip(parts,[6000,2000,2000]):
  if not np.array_equal(part.split_index.to_numpy(),np.arange(n)):raise ValueError('Split order mismatch')
 return X,y,names,df.device_id.to_numpy()
def partition(c,y,device):
 tr=np.arange(6000);va=np.arange(6000,8000);te=np.arange(8000,10000)
 gv=va[~np.isin(c[va],c[te])];gt=tr[~np.isin(c[tr],c[np.r_[gv,te]])]
 rng=np.random.RandomState(42);mt=np.sort(np.concatenate([rng.choice(tr[y[tr]==k],int((y[gt]==k).sum()),replace=False) for k in [0,1]]))
 dt= np.flatnonzero(device==4);dv=np.flatnonzero((device==6)&~np.isin(c,c[dt]));dr=np.flatnonzero(~np.isin(device,[4,6])&~np.isin(c,np.r_[c[dt],c[dv]]))
 return {'original_train':tr,'original_val':va,'original_test':te,'group_train':gt,'group_val':gv,'group_test':te,'matched_train':mt,'matched_val':va,'matched_test':te,'device_train':dr,'device_val':dv,'device_test':dt}
def validate_splits(s,c,y,device):
 for name in ['original','group','matched','device']:
  parts=[s[name+'_'+k] for k in ['train','val','test']]
  assert all(len(set(x))==len(x) and len(np.unique(y[x]))==2 for x in parts)
  assert len(set(np.concatenate(parts)))==sum(map(len,parts))
  if name in ['group','device']:
   for i,j in [(0,1),(0,2),(1,2)]:assert not set(c[parts[i]])&set(c[parts[j]])
  if name=='device':
   for i,j in [(0,1),(0,2),(1,2)]:assert not set(device[parts[i]])&set(device[parts[j]])
 assert np.array_equal(s['group_test'],s['original_test']) and np.array_equal(s['matched_test'],s['original_test'])
 assert np.array_equal(np.bincount(y[s['group_train']]),np.bincount(y[s['matched_train']]))
def ratio(n,d):return float(n/d) if d else None
def metrics(y,pc,pa,g,seen):
 y=np.asarray(y);pc=np.asarray(pc);pa=np.asarray(pa);g=np.asarray(g);seen=np.asarray(seen,dtype=bool)
 assert y.shape==pc.shape==pa.shape==g.shape==seen.shape
 def sub(ix):
  yy,cc,aa,gg=y[ix],pc[ix],pa[ix],g[ix]; eligible=(yy==1)&(cc==1);win=eligible&(aa==0);groups=np.unique(gg[eligible]); rates=[float(win[eligible&(gg==k)].mean()) for k in groups];anywin=int(sum(x>0 for x in rates));allwin=int(sum(x==1 for x in rates));ben=(yy==0)&(cc==0)
  return {'rows':len(yy),'clean_acc':ratio(int((cc==yy).sum()),len(yy)),'adv_acc':ratio(int((aa==yy).sum()),len(yy)),'malicious_rows':int((yy==1).sum()),'clean_detected':int(eligible.sum()),'clean_malicious_recall':ratio(int(eligible.sum()),int((yy==1).sum())),'evaded':int(win.sum()),'row_asr':ratio(int(win.sum()),int(eligible.sum())),'eligible_groups':len(groups),'groups_any_evasion':anywin,'groups_all_evasion':allwin,'group_any_asr':ratio(anywin,len(groups)),'group_mean_asr':float(np.mean(rates)) if rates else None,'benign_flip_rate':ratio(int((ben&(aa==1)).sum()),int(ben.sum())),'clean_group_macro_accuracy':float(np.mean([np.mean(cc[gg==k]==yy[gg==k]) for k in np.unique(gg)])) if len(gg) else None,'inconsistent_clean_groups':int(sum(len(np.unique(cc[gg==k]))>1 for k in np.unique(gg)))}
 return {'all':sub(np.ones(len(y),bool)),'seen_in_train':sub(seen),'unseen_in_train':sub(~seen)}
