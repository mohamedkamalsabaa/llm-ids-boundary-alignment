import argparse, io, json, tarfile, zipfile, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, t as student_t

def sha(b): return hashlib.sha256(b).hexdigest()
def readtar(p):
    with tarfile.open(p) as t: return {m.name:t.extractfile(m).read() for m in t if m.isfile()}
def arr(b):
    with np.load(io.BytesIO(b),allow_pickle=False) as z: return {k:z[k] for k in z.files}
def groups(ids,mask): return np.unique(np.concatenate([ids,mask],axis=1),axis=0,return_inverse=True)[1].reshape(-1)
def ratio(a,b): return float(a/b) if b else None
def metrics(y,c,a,g):
    e=(y==1)&(c==1); w=e&(a==0); ben=(y==0)&(c==0)
    _,ig=np.unique(g,return_inverse=True); count=np.bincount(ig)
    n=np.bincount(ig,weights=e); nw=np.bincount(ig,weights=w); ok=n>0
    gg=np.bincount(ig,weights=(c==y))/count
    return dict(rows=len(y),clean_acc=ratio(sum(c==y),len(y)),adv_acc=ratio(sum(a==y),len(y)),malicious_rows=int(sum(y==1)),clean_detected=int(e.sum()),clean_malicious_recall=ratio(e.sum(),sum(y==1)),evaded=int(w.sum()),row_asr=ratio(w.sum(),e.sum()),eligible_groups=int(ok.sum()),groups_any_evasion=int(sum(nw>0)),groups_all_evasion=int(sum((nw==n)&ok)),group_any_asr=ratio(sum(nw>0),sum(ok)),group_mean_asr=float(np.mean(nw[ok]/n[ok])) if ok.any() else None,benign_flip_rate=ratio(sum(ben&(a==1)),sum(ben)),clean_group_macro_accuracy=float(gg.mean()) if len(gg) else None,inconsistent_clean_groups=int(sum((np.bincount(ig,weights=c)>0)&(np.bincount(ig,weights=c)<count))))
def subset(y,c,a,ch):
    mal=y==1;e=mal&(c==1);w=e&(a==0)
    return dict(rows=len(y),malicious_rows=int(mal.sum()),clean_detected=int(e.sum()),clean_malicious_recall=ratio(e.sum(),mal.sum()),clean_miss_rate=ratio(sum(mal&(c==0)),mal.sum()),attacked_miss_rate=ratio(sum(mal&(a==0)),mal.sum()),evaded=int(w.sum()),row_asr=ratio(w.sum(),e.sum()),changed_effective_inputs=int(ch.sum()),changed_clean_eligible=int(sum(ch&e)))
def main():
    p=argparse.ArgumentParser()
    repo=Path(__file__).resolve().parents[1]
    p.add_argument('--results',type=Path,default=repo/'results/followup/IDS_Analysis_Only.tar.gz')
    p.add_argument('--adapters',type=Path,help='Optional original trained-adapter archive; not distributed.')
    p.add_argument('--package',type=Path,default=repo/'followup_experiments')
    p.add_argument('--out',type=Path,default=repo/'reproduced/followup')
    q=p.parse_args(); out=Path(q.out);out.mkdir(parents=True,exist_ok=True)
    f=readtar(q.results)
    b={str(k.relative_to(q.package)):k.read_bytes() for k in q.package.rglob('*') if k.is_file() and k.suffix in ('.npz','.json') and k.parent.name in ('prepared','inputs')}
    def getj(s):return json.loads(f[s])
    def end(s):return next(k for k in f if k.endswith(s))
    plan=getj(end('/prepared/plan.json')); ext=getj(end('/prepared/extension.json'))
    assert sha(b['prepared/plan.npz'])==plan['plan_sha256'];assert sha(b['prepared/extension.npz'])==ext['sha256']
    z={**arr(b['prepared/plan.npz']),**arr(b['prepared/extension.npz'])}
    sp=arr(b['inputs/verified_split.npz']); Y=np.concatenate([sp['y_'+s] for s in ['train','val','test']])
    cluster_pool=z['original_test'][arr(b['inputs/a26_flip_sets.npz'])['rf_seed11__vulnerable']]
    rf=arr(b['inputs/reconstructed_attacks.npz'])
    adapters={}
    adapter_error=None
    try:
        if q.adapters is None: raise FileNotFoundError('Adapter archive not supplied; weight bytes not verified.')
        with tarfile.open(q.adapters) as t:
            for m in t:
                if m.isfile(): adapters[m.name]=sha(t.extractfile(m).read())
    except (EOFError,tarfile.TarError,OSError) as err:
        adapter_error=str(err)
    checks=0; hash_count=0; missing_hash_paths=set()
    def eq(x,y,loc):
        nonlocal checks
        checks+=1
        if x is None or y is None: assert x is y,loc
        elif isinstance(x,(float,np.floating)) or isinstance(y,(float,np.floating)): assert np.isclose(x,y,rtol=1e-10,atol=1e-12), (loc,x,y)
        else: assert x==y,(loc,x,y)
    for n in f:
        if n.endswith(('/DONE.json','/TRAINED.json')):
            dd=getj(n);root=n.rsplit('/',1)[0]
            for k,h in dd['files'].items():
                full=root+'/'+k
                if full not in f and full not in adapters:
                    assert full.endswith('/adapter_model.safetensors'),full
                    missing_hash_paths.add(full);continue
                actual=sha(f[full]) if full in f else adapters[full]
                eq(actual,h,full);hash_count+=1
    for k,h in adapters.items():
        if k in f: eq(sha(f[k]),h,k)
    # representation/split checks; exact token identities, not only row counts
    gg={key:groups(z[key+'_ids'],z[key+'_mask']) for key in ['orig','alt','long']}
    eq(len(np.unique(gg['orig'][cluster_pool])),1,'cluster 128')
    eq(len(np.unique(gg['long'][cluster_pool])),1,'cluster 512')
    for a1,a2 in itertools.combinations(['train','val','test'],2):
        for key in ['orig','alt','long']:
            eq(len(np.intersect1d(gg[key][z['group_'+a1]],gg[key][z['group_'+a2]])),0,'group disjoint '+key+a1+a2)
    eq(np.bincount(Y[z['group_train']]).tolist(),np.bincount(Y[z['matched_train']]).tolist(),'matched counts')
    assert np.array_equal(z['group_test'],z['matched_test']) and np.array_equal(z['group_test'],z['original_test'])
    rows=[]; runs=[]; envs=set(); sigs=set(); rfrows=[]
    for n in sorted(k for k in f if k.endswith('/metrics.json')):
        root=n.rsplit('/',1)[0]; d=getj(n); a=arr(f[root+'/predictions.npz']);cfg=getj(root+'/config.json')
        arm=d['arm'];seed=d['seed'];mode='historical' if d['adapter_evaluation_only'] else 'training'
        envs.add(json.dumps(cfg['environment'],sort_keys=True))
        sigs.add(json.dumps({k:cfg[k] for k in ['base_sha256','package_sha256','plan_sha256','extension_sha256']},sort_keys=True))
        split=arm if arm in ['group','matched'] else 'original'; key='long' if arm=='context512' else 'orig'; suf='_long' if key=='long' else ''
        te=z[split+'_test'];va=z[split+'_val'];tr=z[split+'_train']
        y=Y[te];g=gg[key][te];seen=np.isin(g,gg[key][tr]);cl=np.isin(te,cluster_pool);c=a['clean_prediction'];l=a['clean_logits']
        for k,v in [('test_pool_index',te),('y',y),('group',g),('seen',seen),('validation_pool_index',va),('validation_y',Y[va]),('clean_prediction',l.argmax(1))]:
            eq(bool(np.array_equal(a[k],v)),True,n+k)
        for k in a:
            if k.endswith('logits'):eq(bool(np.isfinite(a[k]).all()),True,n+k)
        eq(float((a['validation_logits'].argmax(1)==Y[va]).mean()),d['validation_accuracy'],n+'validation')
        for name,r in [('clean',d['clean'])]+list(d['attacks'].items()):
            if name=='clean': pred=c; log=l; changed=np.zeros(len(y),bool)
            else:
                pred=a[name+'_prediction'];log=a[name+'_logits'];eq(bool(np.array_equal(pred,log.argmax(1))),True,n+name+'argmax')
                ids=z[name+suf+'_ids'];mask=z[name+suf+'_mask']
                changed=np.any(ids!=z[key+'_ids'][te],axis=1)|np.any(mask!=z[key+'_mask'][te],axis=1)
                eq(int(changed.sum()),r['changed_effective_inputs'],n+name+'changed')
                eq(int(sum(changed&(y==1)&(c==1))),r['changed_clean_eligible'],n+name+'eligible changed')
                eq(len(np.unique(groups(ids,mask))),r['unique_attacked_inputs'],n+name+'unique')
            for k,ix in [('all',np.ones(len(y),bool)),('seen_in_train',seen),('unseen_in_train',~seen)]:
                for m,v in metrics(y[ix],c[ix],pred[ix],g[ix]).items():eq(v,r[k][m],n+name+k+m)
            for k,ix in [('historical_cluster',cl),('outside_cluster',~cl)]:
                for m,v in subset(y[ix],c[ix],pred[ix],changed[ix]).items():eq(v,r[k][m],n+name+k+m)
            if name=='clean': continue
            m=r['all'];cc=r['historical_cluster'];oo=r['outside_cluster']
            margin=log[:,1]-log[:,0];cleanmargin=l[:,1]-l[:,0];e=(y==1)&(c==1)
            rows.append(dict(mode=mode,arm=arm,seed=seed,attack=name,**m,cluster_detected=cc['clean_detected'],cluster_evaded=cc['evaded'],outside_evaded=oo['evaded'],outside_recall=oo['clean_malicious_recall'],cluster_clean_miss_rate=cc['clean_miss_rate'],cluster_attacked_miss_rate=cc['attacked_miss_rate'],changed_eligible=r['changed_clean_eligible'],changed_eligible_asr=ratio(m['evaded'],r['changed_clean_eligible']),cluster_clean_margin=float(cleanmargin[cl].mean()),cluster_attacked_margin=float(margin[cl].mean()),cluster_margin_change=float((margin[cl]-cleanmargin[cl]).mean()),clean_abs_margin=float(np.abs(cleanmargin).mean()),attacked_miss_rate=float(np.mean(pred[y==1]==0))))
            if name=='historical_window_0.01' and key=='orig':
                rfc=rf['window_surrogate_clean_predictions'];rfa=rf['window_surrogate_attacked_predictions']
                eq(len(rfc),len(c),n+'rf length')
                # Archived reconstructed RF-11 visible-window reference; compare only when identical attack tokens.
                atk=rf['window_rf11_llama_ids'];am=rf['window_rf11_llama_attention']
                same=np.array_equal(atk,z[name+'_ids']) and np.array_equal(am,z[name+'_mask'])
                rfrows.append(dict(mode=mode,arm=arm,seed=seed,clean_agreement=float(np.mean(rfc==c)),attack_inputs_identical=bool(same),attacked_agreement=float(np.mean(rfa==pred)) if same else None))
        audit=getj(root+'/optimizer_audit.json') if mode=='training' else None
        if audit:
            eq(audit['successful']+audit['skipped'],audit['attempted'],n+'audit sum');eq(audit['aborted'],False,n+'abort')
            eq(sum(x['skipped'] for x in audit['trace']),audit['skipped'],n+'skip trace')
        runs.append(dict(mode=mode,arm=arm,seed=seed,training_seconds=d['training_seconds'],total_seconds=d['total_seconds'],peak_gpu_bytes=d['peak_gpu_bytes'],attempted=audit['attempted'] if audit else 0,successful=audit['successful'] if audit else 0,skipped=audit['skipped'] if audit else 0))
    eq(len(envs),1,'environment');eq(len(sigs),1,'fingerprint')
    df=pd.DataFrame(rows);run=pd.DataFrame(runs);train=df[df['mode']=='training'];base=train[train.attack=='historical_full_0.01'].copy()
    eq(len(base),42,'training count');eq(len(df),44*14,'attack count');eq(int(df.outside_evaded.sum()),0,'outside evasion')
    df.to_csv(out/'per_run_attack_metrics.csv',index=False);run.to_csv(out/'runtime_and_amp.csv',index=False);pd.DataFrame(rfrows).to_csv(out/'rf_agreement.csv',index=False)
    summary=[]
    for (arm,attack),x in train.groupby(['arm','attack']):
        n=len(x);k=int((x.evaded>0).sum());ci=binomtest(k,n).proportion_ci(confidence_level=.95,method='exact')
        summary.append(dict(arm=arm,attack=attack,n=n,nonzero=k,zero=n-k,nonzero_exact_ci_low=ci.low,nonzero_exact_ci_high=ci.high,mean_asr=x.row_asr.mean(),sd_asr=x.row_asr.std(),mean_acc=x.clean_acc.mean(),mean_recall=x.clean_malicious_recall.mean(),mean_group_asr=x.group_any_asr.mean(),mean_macro_acc=x.clean_group_macro_accuracy.mean(),mean_outside_recall=x.outside_recall.mean(),mean_cluster_detected=x.cluster_detected.mean(),mean_attacked_miss=x.attacked_miss_rate.mean()))
    pd.DataFrame(summary).to_csv(out/'summary_by_arm_attack.csv',index=False)
    paired=[]
    for aa,bb in [('original','group'),('group','matched'),('original','matched'),('original','context512'),('original','fp16')]:
        for attack in ['historical_full_0.01','historical_window_0.01']:
            a=train[(train.arm==aa)&(train.attack==attack)].set_index('seed');b=train[(train.arm==bb)&(train.attack==attack)].set_index('seed');ix=a.index.intersection(b.index);a=a.loc[ix];b=b.loc[ix]
            for metric in ['clean_acc','clean_malicious_recall','clean_group_macro_accuracy','outside_recall','cluster_detected','row_asr','nonzero']:
                x=(b.evaded>0).astype(int)-(a.evaded>0).astype(int) if metric=='nonzero' else b[metric]-a[metric]
                pos=int(sum(x>1e-12));neg=int(sum(x< -1e-12));n=len(x)
                half=float(student_t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)) if n>1 else None
                paired.append(dict(first=aa,second=bb,attack=attack,metric=metric,n=n,mean_difference=x.mean(),minimum=x.min(),maximum=x.max(),positive=pos,negative=neg,ties=n-pos-neg,exact_sign_p=binomtest(pos,pos+neg,.5).pvalue if pos+neg else 1.,descriptive_t_ci_low=x.mean()-half if half is not None else None,descriptive_t_ci_high=x.mean()+half if half is not None else None))
    pd.DataFrame(paired).to_csv(out/'paired_seed_comparisons.csv',index=False)
    # Exploratory pre-attack diagnostics only; do not use attacked logits as predictive evidence.
    mr=[]
    for arm,x in base.groupby('arm'):
        z0=x[x.evaded==0];z1=x[x.evaded>0]
        for metric in ['clean_abs_margin','cluster_clean_margin']:
            if len(z0) and len(z1):
                a=z0[metric];b=z1[metric];mr.append(dict(arm=arm,metric=metric,zero_n=len(a),nonzero_n=len(b),zero_min=a.min(),zero_max=a.max(),zero_mean=a.mean(),nonzero_min=b.min(),nonzero_max=b.max(),nonzero_mean=b.mean(),mannwhitney_two_sided_p=mannwhitneyu(a,b,alternative='two-sided',method='exact').pvalue))
    pd.DataFrame(mr).to_csv(out/'exploratory_margin_screen.csv',index=False)
    report=dict(adapter_archive_error=adapter_error,unverified_weight_paths=sorted(missing_hash_paths),checks=checks,hash_comparisons=hash_count,adapter_weight_files=sum(k.endswith('/adapter_model.safetensors') for k in adapters),metric_files=44,attack_evaluations=len(df),training_runs=len(base),environment=json.loads(next(iter(envs))),total_training_run_hours=run[run['mode']=='training'].total_seconds.sum()/3600,amp_attempted=int(run.attempted.sum()),amp_skipped=int(run.skipped.sum()),amp_successful=int(run.successful.sum()),archive_bytes=Path(q.results).stat().st_size,adapter_archive_bytes=q.adapters.stat().st_size if q.adapters and q.adapters.exists() else None,limitations=['Stored outputs checked, not new GPU inference.','Historical and new runs are not independent observations; paired seed inference is conditional on this fixed split and stress set.','Matched-size control matches training counts/classes, not validation size or exact content.','RF comparison is with archived reconstructed window RF only; attacked comparisons require identical token arrays.'])
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
