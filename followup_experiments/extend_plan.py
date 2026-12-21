"""CPU-only extension. Offline BPE is checked against archived inputs; real HF check is required on host."""
import argparse,json
from functools import lru_cache
from common import *
from prepare import rf_eval
class OfflineBPE:
 def __init__(self,path):
  import regex
  j=json.loads(Path(path).read_text());m=j['model'];self.v=m['vocab'];self.r={tuple(x.split(' ') if isinstance(x,str) else x):i for i,x in enumerate(m['merges'])};self.rx=regex.compile(j['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']);self.ignore=m.get('ignore_merges',False)
  bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs.copy();n=0
  for b in range(256):
   if b not in bs:bs.append(b);cs.append(256+n);n+=1
  self.enc=dict(zip(bs,map(chr,cs)))
 @lru_cache(maxsize=262144)
 def piece(self,p):
  p=''.join(self.enc[b] for b in p.encode('utf-8'))
  if self.ignore and p in self.v:return (self.v[p],)
  q=list(p)
  while len(q)>1:
   ranks=[self.r.get((a,b),float('inf')) for a,b in zip(q,q[1:])];i=min(range(len(ranks)),key=ranks.__getitem__)
   if ranks[i]==float('inf'):break
   pair=q[i],q[i+1];out=[];k=0
   while k<len(q):
    if k+1<len(q) and (q[k],q[k+1])==pair:out.append(q[k]+q[k+1]);k+=2
    else:out.append(q[k]);k+=1
   q=out
  return tuple(self.v[x] for x in q)
 def encode(self,texts,length):
  ids=np.full((len(texts),length),128009,dtype=np.int64);mask=np.zeros_like(ids)
  for i,s in enumerate(texts):
   t=[v for p in self.rx.findall(s) for v in self.piece(p)][:length];ids[i,:len(t)]=t;mask[i,:len(t)]=1
  return ids,mask

def build(tokpath):
 X,y,n,d=load_inputs();old=np.load(ROOT/'prepared/plan.npz',allow_pickle=False);b=OfflineBPE(tokpath);order=np.arange(40);alt=old['alt_order'];a={};report={}
 def enc(x,o,L):return b.encode(prompts(x,n,o),L)
 for tag,o in [('orig',order),('alt',alt)]:
  i,m=enc(X,o,128);assert np.array_equal(i,old[tag+'_ids']) and np.array_equal(m,old[tag+'_mask']),tag
 print('Exact original and alternate 10k tokenizer replay passed',flush=True)
 a['long_ids'],a['long_mask']=enc(X,order,512)
 assert np.array_equal(a['long_ids'][:,:128],old['orig_ids']);assert np.array_equal(a['long_mask'][:,:128],old['orig_mask'])
 import prepare
 prepare.EPS=[.01,.02,.05,.10]
 for tag,o,seed in [('historical_full',np.arange(115),42),('historical_window',np.arange(10),11)]:
  print('Replaying historical reference',tag,flush=True)
  arr,rr=rf_eval(X,y,old['original_train'],old['original_test'],o,seed,old[tag+'_0.01'])
  for e in ['0.01','0.05','0.10']:assert arr[e].tobytes()==old[tag+'_'+e].tobytes(),(tag,e)
  k=tag+'_0.02';a[k]=arr['0.02'];report[tag]=rr['0.02'];a[k+'_ids'],a[k+'_mask']=enc(a[k],order,128);a[k+'_alt_ids'],a[k+'_alt_mask']=enc(a[k],alt,128)
 for k in list(old.files)+list(a):
  if k.startswith(('historical_','group_full_','group_window_')) and not k.endswith(('_ids','_mask')):
   x=old[k] if k in old else a[k];i,m=enc(x,order,512);a[k+'_long_ids']=i;a[k+'_long_mask']=m
   ii=old[k+'_ids'] if k+'_ids' in old else a[k+'_ids'];mm=old[k+'_mask'] if k+'_mask' in old else a[k+'_mask'];assert np.array_equal(i[:,:128],ii) and np.array_equal(m[:,:128],mm),k
 g=group(a['long_ids'],a['long_mask']);te=old['original_test'];cluster=np.load(ROOT/'inputs/a26_flip_sets.npz')['rf_seed11__vulnerable'];report['representation']={'long_unique_pool':len(np.unique(g)),'long_unique_test':len(np.unique(g[te])),'historical_cluster_long_groups':len(np.unique(g[te[cluster]])),'long_train_test_overlap_group_split':len(set(g[old['group_train']])&set(g[te])),'long_at_cap_rows':int((a['long_mask'].sum(1)==512).sum())}
 assert report['representation']['historical_cluster_long_groups']==1 and report['representation']['long_train_test_overlap_group_split']==0
 save_npz(ROOT/'prepared/extension.npz',**a);report['sha256']=sha(ROOT/'prepared/extension.npz');atomic_json(ROOT/'prepared/extension.json',report);print(report,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tokenizer-json',required=True);a=p.parse_args();build(a.tokenizer_json)
