"""Extended arms and frozen reference conditions. No GPU work on import."""
from common import *

def representation_key(arm):return {'alternative':'alt','context512':'long'}.get(arm,'orig')
def arm_recipe(arm):return {'max_length':512 if arm=='context512' else 128,'base_precision':'fp16' if arm=='fp16' else 'nf4'}
def reference_eps(tag):return [.01,.02,.05,.10] if tag.startswith('historical_') else [.01,.05,.10]
def load_plan():
 with np.load(ROOT/'prepared/plan.npz',allow_pickle=False) as p,np.load(ROOT/'prepared/extension.npz',allow_pickle=False) as e:
  assert not set(p.files)&set(e.files)
  return {**{k:p[k] for k in p.files},**{k:e[k] for k in e.files}}
def verify_extension_hf(path):
 from prepare import tokenizer
 t=tokenizer(path);X,_,names,_=load_inputs();z=load_plan();n=0
 def verify(x,order,L,key):
  nonlocal n
  # Batch to bound memory and preserve order.
  for start in range(0,len(x),256):
   r=t(prompts(x[start:start+256],names,order),truncation=True,max_length=L,padding='max_length',return_tensors='np')
   if not np.array_equal(r['input_ids'],z[key+'_ids'][start:start+256]) or not np.array_equal(r['attention_mask'],z[key+'_mask'][start:start+256]):raise RuntimeError('HF extension tokenizer mismatch: '+key)
  n+=1
 verify(X,np.arange(40),512,'long')
 for tag in ['historical_full','historical_window','group_full','group_window']:
  for ep in reference_eps(tag):
   k=f'{tag}_{ep:.2f}';verify(z[k],np.arange(40),512,k+'_long')
   if ep==.02:
    verify(z[k],np.arange(40),128,k);verify(z[k],z['alt_order'],128,k+'_alt')
 print('PASS actual HF extension token batches:',n)
