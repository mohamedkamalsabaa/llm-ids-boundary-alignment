"""Read-only analysis of archived flip sets on the fingerprint-verified split."""
import argparse, ast, collections, hashlib, itertools, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, transformers, tokenizers
from transformers import AutoTokenizer

def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def write_json(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item()))
def duplicates(keys,mask):
    c=collections.Counter(keys);v=collections.Counter(k for k,m in zip(keys,mask) if m)
    other={k for k,m in zip(keys,mask) if not m}
    return dict(unique_test=len(c),unique_vulnerable=len(v),
                largest_group_test=max(c.values()),largest_group_vulnerable=max(v.values()),
                vulnerable_rows_sharing_input_with_other_test_rows=sum(m and k in other for k,m in zip(keys,mask)))
def import_functions(source,names,namespace):
    tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<original research functions>','exec'),namespace)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--tokenizers',required=True);a=ap.parse_args()
    repo,out,troot=Path(a.repo),Path(a.out),Path(a.tokenizers)
    reconstruction=json.loads((out/'reconstruction.json').read_text())
    assert all(reconstruction['archived_hash_matches'].values())
    z=np.load(out/'verified_split.npz',allow_pickle=False);X=z['X_test'];y=z['y_test'];names=z['feature_names'].tolist()
    provenance=pd.read_csv(out/'split_provenance.csv');rows=provenance[provenance.split=='test'].copy().reset_index(drop=True)
    sets=np.load(repo/'results/session2_defence/a26_flip_sets.npz',allow_pickle=False)
    guided=[k for k in sets.files if k.endswith('__vulnerable') and not k.startswith('random')]
    f=sets[guided[0]];mask=np.isin(np.arange(len(X)),f)
    assert len(f)==len(set(f.tolist()))==300 and np.all((f>=0)&(f<len(X)))
    assert all(np.array_equal(f,sets[k]) for k in guided)
    random=[k for k in sets.files if k.startswith('random') and k.endswith('__vulnerable')]
    ru=set().union(*(set(sets[k].tolist()) for k in random))
    archive=dict(guided_attack_count=len(guided),guided_unique_indices=len(f),pairwise_jaccard_min=1.0,
                 guided_pairs=len(list(itertools.combinations(guided,2))),
                 random_counts={k:len(sets[k]) for k in random},random_union_count=len(ru),
                 random_union_subset_guided=ru<=set(f.tolist()),
                 random_unrecovered_indices=sorted(set(f.tolist())-ru),
                 robust_counts={k:len(sets[k]) for k in sets.files if k.endswith('__robust')},
                 note='Verified archived arrays; no original neural model inference rerun.')
    write_json(out/'archive_set_checks.json',archive)
    nb=json.loads((repo/'notebooks/defence_and_controls.ipynb').read_text())
    original=''.join(nb['cells'][5]['source'])
    ns={'feature_names':names,'N_FEAT':min(40,len(names))}
    import_functions(original,['to_prompt','rows_to_prompts'],ns)
    prompt_fn=ns['rows_to_prompts'];prompts=prompt_fn(X)
    target=prompts[int(f[0])];assert all(prompts[int(i)]==target for i in f)
    (out/'shared_clean_prompt.txt').write_text(target+'\n')
    u,counts=np.unique(X[f],axis=0,return_counts=True)
    differing=np.flatnonzero(np.any(u!=u[0],axis=0))
    representation=dict(serialized_40=duplicates(prompts,mask),
        raw_float32={str(k):duplicates([r.tobytes() for r in X[:,:k]],mask) for k in [7,10,11,40,115]},
        full_vector_group_counts=counts.tolist(),
        full_vector_differences=[dict(index_zero_based=int(j),feature=names[j],values=u[:,j].tolist()) for j in differing],
        shared_prompt_sha256=digest(target),
        exact_prompt_group_equals_archived_300=set(i for i,p in enumerate(prompts) if p==target)==set(f.tolist()))
    rows['archived_vulnerable']=mask
    rows['prompt_sha256']=[digest(p) for p in prompts]
    rows['prompt_group_size']=pd.Series(prompts).map(collections.Counter(prompts)).to_numpy()
    rawgroup={r.tobytes():i for i,r in enumerate(u)}
    rows['vulnerable_raw_vector_group']=[rawgroup.get(r.tobytes(),-1) for r in X]
    compositions={}
    for col in ['device_id','device_name','family','subtype','source_csv']:
        tab=rows.groupby(col).agg(test_count=('archived_vulnerable','size'),vulnerable_count=('archived_vulnerable','sum'))
        tab['vulnerable_fraction']=tab.vulnerable_count/tab.test_count
        tab.to_csv(out/f'composition_{col}.csv')
        compositions[col]=tab.reset_index().to_dict('records')
    pd.crosstab(rows.loc[mask,'device_name'],rows.loc[mask,'subtype']).to_csv(out/'vulnerable_device_by_subtype.csv')
    shared_across={};cross_rows=[]
    for split,key in [('train','train'),('validation','val'),('test','test')]:
        pp=prompt_fn(z['X_'+key]);ii=np.flatnonzero(np.array(pp)==target)
        shared_across[split]=dict(rows=len(ii),label_counts={str(k):int(v) for k,v in collections.Counter(z['y_'+key][ii]).items()})
        part=provenance[(provenance.split==split)&provenance.split_index.isin(ii)]
        cross_rows.append(part)
    pd.concat(cross_rows).to_csv(out/'shared_prompt_across_splits.csv',index=False)
    representation['shared_prompt_across_splits']=shared_across
    representation['test_source_rows_unique']=len(rows[['source_csv','source_row_zero_based']].drop_duplicates())
    representation['failure_source_rows_unique']=len(rows.loc[mask,['source_csv','source_row_zero_based']].drop_duplicates())
    write_json(out/'representation_checks.json',representation)
    tok_results={}
    for model in ['LLaMA-3.2-1B','Qwen2.5-0.5B','Qwen2.5-1.5B']:
        tok=AutoTokenizer.from_pretrained(troot/model,local_files_only=True,trust_remote_code=True)
        if tok.pad_token is None:tok.pad_token=tok.eos_token
        enc=tok(prompts,truncation=True,max_length=128,padding='max_length')
        ids=np.asarray(enc['input_ids'],dtype=np.int64);attention=np.asarray(enc['attention_mask'],dtype=np.int64)
        keys=[(tuple(i),tuple(m)) for i,m in zip(ids,attention)]
        full=tok(prompts,truncation=False,padding=False)['input_ids']
        visible=[]
        for row,seq in zip(X,ids):
            kept=tok.decode(seq.tolist(),skip_special_tokens=True);v=0
            for j in range(40):
                if f'{names[j]}={row[j]:.3f}' not in kept:break
                v=j+1
            visible.append(v)
        vis=np.array(visible);target_key=keys[int(f[0])]
        tx=dict(**duplicates(keys,mask),unique_vulnerable_untruncated_tokens=len({tuple(full[i]) for i in f}),
                unique_test_untruncated_tokens=len({tuple(s) for s in full}),
                settings=dict(max_length=128,truncation=True,padding='max_length',padding_side=tok.padding_side,
                              truncation_side=tok.truncation_side,pad_token_id=tok.pad_token_id,
                              bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,
                              tokenizer_class=type(tok).__name__,is_fast=tok.is_fast),
                shared_full_token_length=len(full[int(f[0])]),shared_token_ids=ids[int(f[0])].tolist(),
                shared_attention_mask=attention[int(f[0])].tolist(),
                shared_decoded_window=tok.decode(ids[int(f[0])].tolist(),skip_special_tokens=True),
                visible_test=dict(min=int(vis.min()),median=float(np.median(vis)),max=int(vis.max())),
                visible_vulnerable=sorted(set(vis[f].tolist())),
                token_group_equals_archived_300={i for i,k in enumerate(keys) if k==target_key}==set(f.tolist()))
        np.savez_compressed(out/(model+'_test_tokens.npz'),input_ids=ids,attention_mask=attention)
        rows[model+'_token_sha256']=[digest(json.dumps(k,separators=(',',':'),default=lambda x:x.item())) for k in keys]
        rows[model+'_complete_features']=vis
        tok_results[model]=tx
        print(model,'vulnerable unique token inputs',tx['unique_vulnerable'],'test unique',tx['unique_test'],flush=True)
    rows.to_csv(out/'test_rows_audited.csv',index=False)
    rows.loc[mask].to_csv(out/'vulnerable_300_rows.csv',index=False)
    write_json(out/'tokenization_checks.json',tok_results)
    write_json(out/'analysis_runtime.json',dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
             sklearn=sklearn.__version__,transformers=transformers.__version__,tokenizers=tokenizers.__version__,
             tokenizer_source='Original named Kaggle model instance version 1 for each model',
             limitations='Original historical token arrays and tokenizer file digests are not archived. No model weights or adapters loaded.'))
    print(json.dumps(representation,indent=2,default=lambda x:x.item()))
if __name__=='__main__':main()
