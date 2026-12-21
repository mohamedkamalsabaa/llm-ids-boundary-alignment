#!/usr/bin/env python3
"""Check historical records on CPU. Internal table keys use the original numbering."""
from pathlib import Path
import hashlib, json, itertools, math, ast, subprocess, sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
R=Path(__file__).resolve().parent
S=R/'results/session1_main'; D=R/'results/session2_defence'; P=R/'results/session3_pgd_corrected'; W=R/'results/session_width_control'; A=R/'representation_audit/results'
read=lambda p:json.loads(p.read_text())
checks={}
def check(name, actual, expected):
    assert actual==expected, (name,actual,expected)
    checks[name]=actual

def close(name,actual,expected,atol=1e-9):
    assert np.isclose(actual,expected,atol=atol,rtol=0), (name,actual,expected)
    checks[name]=float(actual)

def main():
    if not __debug__:
        raise RuntimeError("Run verification without Python -O; assertions must be enabled.")
    # Actual stored feature arrays and source mapping, not summary booleans.
    z=np.load(A/'verified_split.npz',allow_pickle=False); x=z['X_test']; y=z['y_test']; f=np.load(D/'a26_flip_sets.npz',allow_pickle=False)
    idx=f['rf_seed11__vulnerable']; target=set(idx.tolist())
    check('split_sizes',[len(z['X_'+s]) for s in ['train','val','test']],[6000,2000,2000]); check('balanced_labels',[np.bincount(z['y_'+s]).tolist() for s in ['train','val','test']],[[3000,3000],[1000,1000],[1000,1000]])
    refs=read(D/'preflight_5090.json')
    for k in ['X_train','X_test','y_test']:
        check('historical_fingerprint_'+k,hashlib.sha256(np.ascontiguousarray(z[k],dtype=np.float32).tobytes()).hexdigest()[:16],refs[k])
    v=pd.read_csv(A/'vulnerable_300_rows.csv'); t=pd.read_csv(A/'test_rows_audited.csv'); p=pd.read_csv(A/'split_provenance.csv')
    check('source_disjointness',len(p[['source_csv','source_row_zero_based']].drop_duplicates()),10000)
    check('vulnerable_indices',sorted(v.split_index.tolist()),sorted(target));check('vulnerable_device_count',v.device_id.nunique(),9);check('vulnerable_subtypes',v.subtype.value_counts().to_dict(),{'gafgyt.udp':157,'gafgyt.tcp':143});check('vulnerable_labels',int(y[idx].sum()),300)
    check('float32_full_groups',sorted(np.unique(x[idx],axis=0,return_counts=True)[1].tolist()),[138,162]);check('float32_prefix_groups',len(np.unique(x[idx,:40],axis=0)),1)
    raw=np.load(A/'vulnerable_before_float32.npz',allow_pickle=False);check('float64_source_indices',sorted(raw['test_indices'].tolist()),sorted(target));check('float64_full_groups',len(np.unique(raw['X_float64'],axis=0)),300);check('float64_prefix_groups',len(np.unique(raw['X_float64'][:,:40],axis=0)),1)
    import importlib.util
    spec=importlib.util.spec_from_file_location('representation',R/'representation_audit/summarize_representation.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    metrics=mod.report(A);check('representation_metrics_recalculated',metrics,read(A/'representation_metrics.json'))
    # Independently group the actual token and attention arrays, including mixed-label ceiling.
    for name,count in [('LLaMA-3.2-1B',1693),('Qwen2.5-0.5B',1626),('Qwen2.5-1.5B',1626)]:
        tok=np.load(A/(name+'_test_tokens.npz'),allow_pickle=False); keys=np.c_[tok['input_ids'],tok['attention_mask']]; _,group=np.unique(keys,axis=0,return_inverse=True)
        check(name+'_shape',list(tok['input_ids'].shape),[2000,128]);check(name+'_unique_inputs',len(set(group.tolist())),count);check(name+'_vulnerable_groups',len(set(group[idx].tolist())),1)
        sizes=np.bincount(group); positives=np.bincount(group,weights=y); errors=int(np.minimum(positives,sizes-positives).sum());check(name+'_unavoidable_errors',errors,0 if name.startswith('LLaMA') else 6)
        g=group==group[idx[0]];check(name+'_collision_composition',[int(g.sum()),int(y[g].sum())],[300,300] if name.startswith('LLaMA') else [306,300])
        # Check each CSV token hash against actual token/mask arrays, exact serializer used in audit.
        hh=[hashlib.sha256(json.dumps((tuple(map(int,ii)),tuple(map(int,mm))),separators=(',',':')).encode()).hexdigest() for ii,mm in zip(tok['input_ids'],tok['attention_mask'])]
        check(name+'_hash_rows_match',bool(np.array_equal(hh,t[name+'_token_sha256'].to_numpy())),True)
    adv=np.load(A/'reconstructed_attacks.npz',allow_pickle=False);pc=adv['window_surrogate_clean_predictions'];pa=adv['window_surrogate_attacked_predictions'];eligible=(y==1)&(pc==1);success=eligible&(pa==0)
    check('RF_eligible_and_evaded',[int(eligible.sum()),int(success.sum())],[998,300]);check('RF_reconstructed_failure_indices',sorted(np.flatnonzero(success).tolist()),sorted(target));check('RF_attack_fingerprint',hashlib.sha256(np.ascontiguousarray(adv['full_rf42_adv'],dtype=np.float32).tobytes()).hexdigest()[:16],refs['adv'])
    close('feature_range_min',float(np.ptp(x,axis=0).min()),1.410233,atol=1e-6)
    close('feature_range_max_rounded',float(np.ptp(x,axis=0).max()/1e17),5.67,atol=.005)
    # guided and random sets from NPZ
    guided=[set(f[k].tolist()) for k in f.files if k.endswith('__vulnerable') and not k.startswith('random')];random=[set(f[k].tolist()) for k in f.files if k.endswith('__vulnerable') and k.startswith('random')]
    check('guided_sets',len(guided),8);check('guided_pairwise_Jaccard',[len(a&b)/len(a|b) for a,b in itertools.combinations(guided,2)],[1.0]*28);check('all_random_within_guided',all(a<=target for a in random),True);check('random_union',len(set.union(*random)),295);close('mean_random_ratio',np.mean([len(a)/300 for a in random]),883/1800);close('max_random_ratio',max(map(len,random))/300,.52)
    # Table I: values directly from visibility records, including restored RT audit.
    for name,j,acc,expected in [('N-BaIoT',read(S/'e1_visibility_nb.json')['per_model'],[d['acc'] for d in read(S/'a5_visible_surrogate.json')['signal_by_subset'][:2]],[115,7,104,.999,.996]),('CICIoT2023',read(S/'e1_visibility_cic.json')['per_model'],[d['acc'] for d in read(S/'a5c_visible_surrogate_cic.json')['signal_by_subset'][:2]],[46,10,31,.953,.902]),('RT-IoT2022',read(S/'a10b_summary.json')['per_model_visibility'],[read(S/'a10b_summary.json')[k]['ceiling'] for k in ['full_space','visible_space']],[81,8,69,.995,.9905])]:
        n=next(iter(j.values()))['n_features_total'];vis=min(d['visible_min'] for d in j.values());hid=n-max(d['visible_max'] for d in j.values());check('table_I_'+name,[n,vis,hid,*acc],expected)
    e=pd.read_csv(S/'e1_context_decomposition_nb.csv');fg=e[e.attack=='FGSM'];worst=fg.groupby(['model','variant']).delta.min(); exp={'RandomForest':[-.15,-.1485,-.15],'Qwen2.5-0.5B':[-.15,-.147,0],'Qwen2.5-1.5B':[-.15,-.147,0],'LLaMA-3.2-1B':[-.15,-.15,0]}
    for model,values in exp.items():
        for variant,value in zip(['ALL','VIS','HID'],values):close('table_II_'+model+'_'+variant,worst.loc[model,variant],value)
    absd=pd.read_csv(S/'absolute_fgsm_reported_models.csv');check('absolute_FGSM_budgets',absd.eps.tolist(),[.01,.05,.1]);
    for model,value in [('RF',-.15),('Qwen2.5-0.5B',-.15),('Qwen2.5-1.5B',-.15),('LLaMA-3.2-1B',0)]:close('absolute_delta_'+model,(absd[model+'_adv']-absd[model+'_clean']).min(),value)
    agreement=pd.read_csv(S/'a12_three_corpus_table.csv'); vals=agreement.flips_shared/(agreement.flips_model+agreement.flips_surrogate-agreement.flips_shared); check('table_IV_Jaccards',np.round(vals,3).tolist(),[.990,.990,1,.047,.028,.019,.053,.068,0])
    # Additional checks of the tabular records and underlying saved sets.
    for dataset, filename, key, expected in [
        ('NB', 'e1_visibility_nb.json', 'per_model', [[10,11,11],[7,9,9]]),
        ('CIC', 'e1_visibility_cic.json', 'per_model', [[14,15,15],[10,11,12]]),
        ('RT', 'a10b_summary.json', 'per_model_visibility', [[11,12,12],[8,9,9]])]:
        vrec=read(S/filename)[key]
        triplets=[[vrec[m][k] for k in ('visible_min','visible_median','visible_max')] for m in ('LLaMA-3.2-1B','Qwen2.5-0.5B','Qwen2.5-1.5B')]
        check('table_I_visible_triplets_'+dataset,triplets,[expected[0],expected[1],expected[1]])
        check('table_I_probe_sizes_'+dataset,[d['n_probe'] for d in vrec.values()],[64]*3)
    vnb=read(S/'e1_visibility_nb.json')
    close('full_surrogate_visible_gradient_density',vnb['grad_density_visible_full_surrogate'],.0215)
    close('refitted_visible_gradient_density',vnb['grad_density_visible_used'],.19542857142857142)
    close('gradient_density_ratio_rounded',round(vnb['grad_density_visible_used']/vnb['grad_density_visible_full_surrogate'],1),9.1)
    counts=pd.read_csv(S/'token_count_ablation.csv').set_index('n_feats')
    check('token_count_10_and_40',counts.loc[[10,40],['llama_avg','qwen_avg']].values.tolist(),[[116.2,146.6],[420.2,550.2]])
    a26=pd.read_csv(D/'a26_window_random_and_sets.csv')
    check('table_III_attack_kind_counts',a26.kind.value_counts().to_dict(),{'guided':8,'random_dense':3,'random_support':3})
    check('table_III_set_sizes_match_csv',all(len(f[row.attack+'__vulnerable'])==row.flips_vulnerable and len(f[row.attack+'__robust'])==row.flips_robust for row in a26.itertuples()),True)
    check('table_III_other_adapter_zero_evasion',bool((a26.evasion_robust==0).all()),True)
    check('table_III_guided_300_each',bool((a26.loc[a26.kind=='guided','flips_vulnerable']==300).all()),True)
    close('table_III_neural_surrogate_evasion',a26.loc[a26.attack=='MLP','surrogate_evasion'].iloc[0],.31763527054108215)
    check('table_IV_clean_agreement',agreement.agreement_clean.tolist(),[.9965,.996,1.,.9295,.902,.922,.983,.981,.991])
    check('table_IV_kappa_rounded',agreement.kappa_clean.round(3).tolist(),[.993,.992,1.,.859,.804,.844,.966,.962,.982])
    check('table_IV_flip_counts',agreement[['flips_surrogate','flips_model']].values.tolist(),[[303,306],[303,306],[300,300],[28,39],[28,45],[37,18],[10,50],[10,69],[15,65]])
    abs_overlap=pd.read_csv(S/'fgsm_flip_overlap.csv')
    check('table_II_absolute_flip_counts',abs_overlap.flips.tolist(),[300,300,0])
    check('table_II_absolute_jaccards',abs_overlap.jaccard.tolist(),[1.,1.,0.])
    pairs=pd.concat([e,pd.read_csv(S/'e1_context_decomposition_cic.csv')],ignore_index=True)
    pairs=pairs[pairs.role=='target']
    for col,mean,dz in [('delta',-.0573333333333333,-.8330543326959923),('evasion_asr',.1153881506872192,.8123121951367457)]:
        tab=pairs.groupby(['dataset','model','attack','eps','variant'])[col].mean().unstack().dropna(subset=['VIS','HID'])
        diff=tab.VIS-tab.HID
        check('paired_n_'+col,len(diff),36)
        close('paired_mean_'+col,diff.mean(),mean)
        close('paired_dz_'+col,diff.mean()/diff.std(ddof=1),dz)
        pv=float(wilcoxon(tab.VIS,tab.HID,zero_method='wilcox',alternative='two-sided').pvalue)
        if not pv<1e-5: raise AssertionError((col,pv))
        checks['paired_nominal_p_'+col]=pv
    # Historical run assignments; first sweep is a summary, not an independent CSV.
    sw=pd.read_csv(S/'a13_seed_distribution.csv'); r1=set(read(S/'a18_prediction.json')['motivating_observation']['sweep_1_robust']);r2=set(sw.loc[sw.robust,'seed']);check('sweep_counts_and_changes',[len(r1),len(r2),len(r1^r2)],[4,6,4]); check('second_sweep_evasion_values',sorted(sw.evasion_asr.unique().round(6).tolist()),[0,.300601]);check('second_sweep_clean_range',[sw.clean_acc.min(),sw.clean_acc.max()],[.9985,.999]);
    reps=pd.read_csv(S/'a18_determinism.csv');check('fragile_repeat_count',len(reps),10);check('fragile_repeat_flips',sorted(reps.n_flips.unique().tolist()),[300]);check('zero_repeat_count',len(pd.read_csv(D/'a22_robust_determinism.csv')),5)
    hw=pd.read_csv(W/'a20_partial_hardware_check.csv');check('third_session_stable_seed_repeat',int((hw.expected==hw.observed).sum()),6)
    a20=read(W/'a20_result.json');check('matched_width_Qwen_zero',a20['per_model']['Qwen2.5-0.5B']['n_robust'],10)
    a21=pd.read_csv(D/'a21_attack_validity.csv');check('A21_count_ties_reversals',[len(a21),int((a21.gap==0).sum()),int((a21.gap<0).sum())],[15,3,0]);check('A21_registered_seed_gap_failed',bool((a21.loc[a21.kind=='surrogate_seed','gap']<.1).any()),True);check('A21_registered_family_gap_failed',bool((a21.loc[a21.kind=='surrogate_family','gap']<.1).any()),True)
    m=read(S/'a15_result.json');close('margin_one_sided_p',mannwhitneyu(m['robust_margins'],m['vulnerable_margins'],alternative='greater',method='exact').pvalue,0.1761904761904762)
    weight=read(S/'a17_result.json'); w=pd.read_csv(S/'a17_weight_features.csv'); cols=[d['feature'] for d in weight['per_feature']];mask=w.robust.to_numpy(bool);arr=w[cols].to_numpy(float)
    def separates(mask):
        a,b=arr[mask],arr[~mask];return int(((a.min(0)>b.max(0))|(b.min(0)>a.max(0))).sum())
    obs=separates(mask);check('weight_statistics_and_separators',[len(cols),obs],[34,0]);null=[]
    for c in itertools.combinations(range(len(w)),int(mask.sum())):
        msk=np.zeros(len(w),bool);msk[list(c)]=True;null.append(separates(msk))
    close('weight_familywise_p_exhaustive',np.mean(np.asarray(null)>=obs),1.)
    a28=read(P/'a28_result.json'); v28=[d for d in a28['generation_log'] if d['variant']=='VIS' and d['eps']==.1];check('PGD_VIS_inferior_iterates',v28[0]['n_samples_final_worse_than_best'],511)
    pg=pd.read_csv(P/'a28_pgd_monotone.csv');pg=pg[pg.role=='target'];piv=pg.pivot(index=['variant','eps','model','quant'],columns='attack',values='evasion_asr');piv=piv[piv['PGD-final']>0]; delta=piv['PGD-best']-piv['PGD-final'];check('PGD_nonzero_decreases_increases',[len(piv),int((delta<0).sum()),int((delta>0).sum())],[17,7,0]);close('PGD_max_drop',-delta.min(),.013026,atol=1e-6)
    # Code syntax and notebook code cells.
    for entry in (R / 'MANIFEST.sha256').read_text().splitlines():
        py = R / entry.split('  ', 1)[1]
        if py.suffix == '.py':
            ast.parse(py.read_text(encoding='utf-8'), filename=str(py))
    n=0
    for nb in (R/'notebooks').glob('*.ipynb'):
        for c in read(nb)['cells']:
            if c['cell_type']=='code':ast.parse(''.join(c['source']),filename=str(nb));n+=1
    checks['compiled_notebook_cells']=n
    # Restored file hashes.
    for item in read(R/'results/artifact_provenance.json')['restored_records']:
        assert hashlib.sha256((R/item['path']).read_bytes()).hexdigest()==item['sha256']
    checks['restored_record_hashes']='matched'
    print(f'PASS: {len(checks)} checks; CPU archived evidence only. No neural inference or retraining.')
    return checks
if __name__=='__main__':main()
