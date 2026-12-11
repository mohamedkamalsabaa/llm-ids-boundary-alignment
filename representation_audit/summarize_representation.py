#!/usr/bin/env python3
"""Read-only audit of a pre-existing NBaIoT_300_Audit/results directory.

No GPU, datasets, or neural-adapter inference are required. Reuses reconstructed
feature arrays and original-format test token-hash records; does not guess
unavailable training/validation token hashes.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

def report(a: Path):
    z=np.load(a/'verified_split.npz',allow_pickle=False)
    df=pd.read_csv(a/'test_rows_audited.csv')
    adv=np.load(a/'reconstructed_attacks.npz',allow_pickle=False)
    assert all(len(z['X_'+s])==len(z['y_'+s]) for s in ['train','val','test'])
    assert len(df)==len(z['X_test'])==2000
    assert np.array_equal(df['label'].to_numpy(),z['y_test'])

    def rowkeys(x):
        # Matches the exact source to_prompt() serialization from the archived notebook.
        names=z['feature_names'][:40]
        return ['Classify IoT network traffic as Normal or Anomaly. Network features: '+
                ', '.join(f'{names[j]}={row[j]:.3f}' for j in range(len(names))) for row in x]
    pp={s:rowkeys(z['X_'+key]) for s,key in [('train','train'),('validation','val'),('test','test')]}
    hashed=[hashlib.sha256(p.encode()).hexdigest() for p in pp['test']]
    assert (df['prompt_sha256'].to_numpy()==np.asarray(hashed)).all(), 'Prompt hashes disagree with independent serialization'
    original_set=json.loads((a/'representation_checks.json').read_text())
    assert len(set(pp['test']))==original_set['serialized_40']['unique_test']==1700
    out={'dataset':{'split_sizes':{s:len(v) for s,v in pp.items()}, 'test_count':2000,
                    'source_rows_distinct_in_test':int(df[['source_csv','source_row_zero_based']].drop_duplicates().shape[0])}}
    overlap={}
    for split in ['train','validation','test']:
        vals=pp[split];counter=collections.Counter(vals)
        overlap[split]={'unique_serialized_40':len(counter),'duplicate_groups':sum(n>1 for n in counter.values()),
                        'rows_in_duplicate_groups':sum(n for n in counter.values() if n>1)}
    sets={s:set(v) for s,v in pp.items()}
    cross={}
    for s1,s2 in [('train','test'),('validation','test'),('train','validation')]:
        common=sets[s1]&sets[s2]
        cross[f'{s1}_vs_{s2}']={'shared_unique_prompts':len(common),
           f'{s1}_rows_in_shared_prompts':sum(v in common for v in pp[s1]),
           f'{s2}_rows_in_shared_prompts':sum(v in common for v in pp[s2])}
    for s in ['train','validation']:
        common=sets[s]&sets['test']
        cross[f'test_rows_also_{s}']=int(sum(p in common for p in pp['test']))
    anytrainval=(sets['train']|sets['validation'])&sets['test']
    cross['test_rows_also_train_or_validation']=sum(p in anytrainval for p in pp['test'])
    out['serialized_40_overlap']={'within_splits':overlap,'across_splits':cross,
                                  'note':'Exact prompt equality implies identical token IDs for any deterministic tokenizer at identical settings; this does not exhaust all additional truncation collisions.'}
    token={}
    for model,col in [('LLaMA-3.2-1B','LLaMA-3.2-1B_token_sha256'),('Qwen2.5-0.5B','Qwen2.5-0.5B_token_sha256'),('Qwen2.5-1.5B','Qwen2.5-1.5B_token_sha256')]:
        tab=df.groupby(col,sort=False)
        classes=tab.label.agg(['count','sum'])
        mismatch=(classes[['count','sum']].min(axis=1) if False else np.minimum(classes['sum'],classes['count']-classes['sum']))
        g=classes.sort_values('count',ascending=False).iloc[0]
        largest=df[df[col]==classes['count'].idxmax()]
        token[model]={'unique_test_inputs':len(classes),'groups_larger_than_one':int((classes['count']>1).sum()),
                      'rows_in_duplicate_groups':int(classes.loc[classes['count']>1,'count'].sum()),
                      'mixed_label_groups':int((mismatch>0).sum()),
                      'unavoidable_test_errors_from_mixed_groups':int(mismatch.sum()),
                      'theoretical_test_accuracy_ceiling':round(1-float(mismatch.sum())/len(df),6),
                      'largest_identical_input_group':{'rows':len(largest),'attack_label_rows':int(largest.label.sum()),
                            'benign_label_rows':int((largest.label==0).sum()),
                            'archived_vulnerable_rows':int(largest.archived_vulnerable.sum())}}
    out['tokenized_test'] = token

    clean=adv['window_surrogate_clean_predictions']
    attacked=adv['window_surrogate_attacked_predictions']; y=z['y_test']
    eligible=(y==1)&(clean==1); success=eligible&(attacked==0)
    assert int(eligible.sum())==998 and int(success.sum())==300
    clean_keys=df['LLaMA-3.2-1B_token_sha256'].to_numpy()
    uq_e=len(set(clean_keys[eligible]));uq_s=len(set(clean_keys[success]))
    assert (uq_e,uq_s)==(699,1)
    out['reconstructed_window_RF']={'eligible_attack_rows':int(eligible.sum()),'evaded_rows':int(success.sum()),
       'row_weighted_evasion':round(float(success.sum()/eligible.sum()),8),
       'eligible_unique_clean_LLaMA_inputs':uq_e,'successful_unique_clean_LLaMA_inputs':uq_s,
       'distinct_clean_input_fraction':round(uq_s/uq_e,8),
       'note':'Unique-input rate is calculated for independently reconstructed WINDOW RF, not rerun LLaMA inference. Attacked representations are not the denominator.'}
    shared=df[df.archived_vulnerable]
    assert len(shared)==300
    out['vulnerable_300']={'distinct_source_rows':int(shared[['source_csv','source_row_zero_based']].drop_duplicates().shape[0]),
             'unique_serialized_clean_prompts':int(shared.prompt_sha256.nunique()),
             'unique_LLaMA_token_inputs':int(shared['LLaMA-3.2-1B_token_sha256'].nunique()),
             'device_count':int(shared.device_id.nunique()),'subtypes':{k:int(v) for k,v in shared.subtype.value_counts().items()},
             'shared_prompt_other_split':original_set['shared_prompt_across_splits']}
    assert out['tokenized_test']['Qwen2.5-0.5B']['largest_identical_input_group']==out['tokenized_test']['Qwen2.5-1.5B']['largest_identical_input_group']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit-results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=report(args.audit_results);args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False));print('OK ->',args.output)
