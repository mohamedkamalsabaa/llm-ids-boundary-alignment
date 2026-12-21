"""Audit reconstruction only: original RF functions, no neural inference/training."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from transformers import AutoTokenizer
from analyze_samples import import_functions,write_json

ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True);ap.add_argument('--out',required=True)
ap.add_argument('--tokenizers',required=True);a=ap.parse_args();repo,out=Path(a.repo),Path(a.out)
z=np.load(out/'verified_split.npz');X=z['X_test'];y=z['y_test'];train=z['X_train'];yt=z['y_train']
sets=np.load(repo/'results/session2_defence/a26_flip_sets.npz');f=sets['rf_seed11__vulnerable']
ns={'np':np,'EX_REL_DELTA':1e-3}
funcs=['ex_scale_matrix','ex_feature_scales','ex_rf_grad_sign_scaled','ex_fgsm_scaled']
import_functions((repo/'code/cell_A2_scale_aware.py').read_text(),funcs,ns)
sc,_=ns['ex_feature_scales'](X,mode='prop');lo,hi=X.min(0),X.max(0)
nb=json.loads((repo/'notebooks/defence_and_controls.ipynb').read_text())
ns.update(feature_names=z['feature_names'].tolist(),N_FEAT=40)
import_functions(''.join(nb['cells'][5]['source']),['to_prompt','rows_to_prompts'],ns)
tok=AutoTokenizer.from_pretrained(Path(a.tokenizers)/'LLaMA-3.2-1B',local_files_only=True,trust_remote_code=True)
if tok.pad_token is None:tok.pad_token=tok.eos_token
report={};saved={}
for tag,k,seed in [('full_rf42',115,42),('window_rf11',10,11)]:
    rf=RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=-1).fit(train[:,:k],yt)
    grad=ns['ex_rf_grad_sign_scaled'](X[:,:k],rf,np.ones(k,bool),sc[:,:k],1e-5)
    adv=X.copy();adv[:,:k]=ns['ex_fgsm_scaled'](X[:,:k],grad,.01,np.ones(k,bool),lo[:k],hi[:k],sc[:,:k])
    pc=rf.predict(X[:,:k]);pa=rf.predict(adv[:,:k]);flips=np.flatnonzero(pc!=pa)
    eligible=(y==1)&(pc==1);n=int(eligible.sum());success=int(((pa==0)&eligible).sum())
    prompts=ns['rows_to_prompts'](adv)
    enc=tok(prompts,truncation=True,max_length=128,padding='max_length')
    ids=np.asarray(enc['input_ids']);attn=np.asarray(enc['attention_mask'])
    h=hashlib.sha256(np.ascontiguousarray(adv,dtype=np.float32).tobytes()).hexdigest()
    result=dict(surrogate_clean_accuracy=float((pc==y).mean()),surrogate_eligible_attack_rows=n,
                surrogate_evasion_successes=success,surrogate_evasion=success/n,
                surrogate_flip_count=len(flips),surrogate_flips_equal_archived_300=np.array_equal(flips,f),
                adv_sha256=h,unique_vulnerable_adv_prompt_count=len({prompts[i] for i in f}),
                unique_vulnerable_adv_token_count=len({(tuple(ids[i]),tuple(attn[i])) for i in f}),
                vulnerable_gradient_unique_rows=len(np.unique(grad[f],axis=0)),
                first_vulnerable_nonzero_gradient_features=[dict(index=int(j),name=str(z['feature_names'][j]),sign=float(grad[f[0],j])) for j in np.flatnonzero(grad[f[0]])],
                changed_serialized_features=[dict(index=int(j),name=str(z['feature_names'][j]),clean=float(X[f[0],j]),attacked=float(adv[f[0],j])) for j in np.flatnonzero(X[f[0],:40]!=adv[f[0],:40])])
    if tag=='full_rf42':result['archived_adv_fingerprint_match']=h[:16]=='00ff43126b8a80ac'
    else:
        saved['window_gradient']=grad
        saved['window_surrogate_clean_predictions']=pc
        saved['window_surrogate_attacked_predictions']=pa
    saved[tag+'_adv']=adv;saved[tag+'_llama_ids']=ids;saved[tag+'_llama_attention']=attn
    report[tag]=result
    (out/(tag+'_shared_attacked_prompt.txt')).write_text(prompts[f[0]]+'\n')
    print(tag,json.dumps(result),flush=True)
report['scope']='New CPU audit reconstruction of the original RF recipe. Original neural adapters were not available and their predictions were not rerun. Original records are unchanged.'
write_json(out/'attack_reconstruction_checks.json',report)
np.savez_compressed(out/'reconstructed_attacks.npz',**saved)
