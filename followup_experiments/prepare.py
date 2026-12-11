"""Reproduce CPU plans. No CUDA, no model training. Use the original local tokenizer."""
import argparse,json,platform
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import sklearn
from common import *
import historical_scale as hs

def encode(tok,X,names,order):
 a=tok(prompts(X,names,order),truncation=True,max_length=128,padding='max_length',return_tensors='np');return np.asarray(a['input_ids'],np.int64),np.asarray(a['attention_mask'],np.int64)
def tokenizer(path):
 from transformers import AutoTokenizer
 t=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
 if t.pad_token is None:t.pad_token=t.eos_token
 if t.pad_token_id!=128009 or t.padding_side!='right' or t.truncation_side!='right':raise RuntimeError('Original tokenizer settings differ')
 return t

def rf_eval(X,y,tr,te,order,seed,archived=None):
 """Historical numerical benchmark only, no network traffic generation."""
 xx=X[te][:,order]; model=RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=1).fit(X[tr][:,order],y[tr]);pc=model.predict(xx);mask=np.ones(len(order),bool);scale,_=hs.ex_feature_scales(xx,'prop');g=hs.ex_rf_grad_sign_scaled(xx,model,mask,scale,1e-5);eligible=(y[te]==1)&(pc==1);arr={};out={}
 for ep in EPS:
  a=X[te].copy();a[:,order]=hs.ex_fgsm_scaled(xx,g,ep,mask,xx.min(0),xx.max(0),scale);pa=model.predict(a[:,order]);win=eligible&(pa==0);tag=f'{ep:.2f}';arr[tag]=a;out[tag]={'clean_accuracy':float((pc==y[te]).mean()),'eligible':int(eligible.sum()),'evaded':int(win.sum()),'asr':ratio(int(win.sum()),int(eligible.sum())),'guard_pass':bool(eligible.sum() and win.sum()/eligible.sum()>=.05),'gradient_density':float((g!=0).mean())}
 if archived is not None and (arr['0.01'].dtype!=archived.dtype or arr['0.01'].tobytes()!=archived.tobytes()):raise RuntimeError('Historical RF byte replay failed; check sklearn and numpy versions before paying for training')
 return arr,out

def build(encode_fn,output):
 X,y,names,dev=load_inputs();original=np.arange(40);alt=np.r_[np.arange(15,30),np.arange(15),np.arange(30,40)]; oi,om=encode_fn(X,names,original);ai,am=encode_fn(X,names,alt)
 archived=np.load(ROOT/'inputs/LLaMA-3.2-1B_test_tokens.npz',allow_pickle=False)
 assert np.array_equal(oi[8000:],archived['input_ids']) and np.array_equal(om[8000:],archived['attention_mask'])
 c=components(group(oi,om),group(ai,am));s=partition(c,y,dev);validate_splits(s,c,y,dev)
 old=np.load(ROOT/'inputs/reconstructed_attacks.npz',allow_pickle=False);arrays=dict(s,orig_ids=oi,orig_mask=om,alt_ids=ai,alt_mask=am,component=c,alt_order=alt);report={'runtime':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__},'splits':{},'rf':{},'protocol':'fixed original test; purge training/validation overlap under union of both representations; H-first reorders the same 40 features; no HHjit added; device 4 test, 6 validation; historical stress set is external fixed reference'}
 for a in ['original','group','matched','device']:
  report['splits'][a]={k:{'rows':len(s[a+'_'+k]),'labels':np.bincount(y[s[a+'_'+k]],minlength=2).tolist(),'components':len(np.unique(c[s[a+'_'+k]]))} for k in ['train','val','test']}
  report['splits'][a]['train_test_shared_components']=len(set(c[s[a+'_train']])&set(c[s[a+'_test']]))
 report['representations']={'original_unique':len(np.unique(group(oi,om))),'alternative_unique':len(np.unique(group(ai,am))),'largest_component':int(np.bincount(c).max())}
 for tag,split,order,seed,key in [('historical_full','original',np.arange(115),42,'full_rf42_adv'),('historical_window','original',np.arange(10),11,'window_rf11_adv'),('group_full','group',np.arange(115),42,None),('group_window','group',np.arange(10),42,None),('device_full','device',np.arange(115),42,None),('device_window','device',np.arange(10),42,None)]:
  print('CPU reference:',tag,flush=True);aa,rr=rf_eval(X,y,s[split+'_train'],s[split+'_test'],order,seed,old[key] if key else None);report['rf'][tag]=rr
  for ep,a in aa.items():arrays[tag+'_'+ep]=a
  if key:
   ii,mm=encode_fn(aa['0.01'],names,original);assert np.array_equal(ii,old[key.replace('_adv','_llama_ids')]) and np.array_equal(mm,old[key.replace('_adv','_llama_attention')])
 # Cache all evaluation tokens (same historical arrays across original/group/matched/alternative).
 for k,a in list(arrays.items()):
  if k.startswith(('historical_','group_full_','group_window_','device_full_','device_window_')):
   i,m=encode_fn(a,names,original);arrays[k+'_ids']=i;arrays[k+'_mask']=m
   if not k.startswith('device_'):
    i,m=encode_fn(a,names,alt);arrays[k+'_alt_ids']=i;arrays[k+'_alt_mask']=m
 save_npz(output,**arrays);report['plan_sha256']=sha(output);atomic_json(Path(output).with_suffix('.json'),report);return report

def verify_hf(path,plan):
 t=tokenizer(path);X,y,names,dev=load_inputs();z=np.load(plan,allow_pickle=False);n=0
 for key,order in [('orig',np.arange(40)),('alt',z['alt_order'])]:
  i,m=encode(t,X,names,order);assert np.array_equal(i,z[key+'_ids']) and np.array_equal(m,z[key+'_mask']),key;n+=1
 for k in z.files:
  if not k.endswith(('_ids','_mask')) and k.startswith(('historical_','group_full_','group_window_','device_full_','device_window_')):
   for suffix,order in [('',np.arange(40)),('_alt',z['alt_order'])]:
    if k+suffix+'_ids' not in z:continue
    i,m=encode(t,z[k],names,order);assert np.array_equal(i,z[k+suffix+'_ids']) and np.array_equal(m,z[k+suffix+'_mask']),k+suffix;n+=1
 validate_splits(z,z['component'],y,dev);print(f'PASS: real HF tokenizer exactly agrees on {n} token batches; split checks passed')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tokenizer',required=True);p.add_argument('--plan',type=Path,default=ROOT/'prepared/plan.npz');p.add_argument('--rebuild',action='store_true');a=p.parse_args()
 if a.rebuild:
  if a.plan.exists():raise SystemExit('Choose a new --plan path; do not overwrite the frozen design')
  t=tokenizer(a.tokenizer);build(lambda X,n,o:encode(t,X,n,o),a.plan)
 else:verify_hf(a.tokenizer,a.plan)
