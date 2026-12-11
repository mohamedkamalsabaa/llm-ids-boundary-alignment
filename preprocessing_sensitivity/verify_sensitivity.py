"""Recompute the archived group-based sensitivity metrics; no model inference."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
manifest=json.loads((R/'MANIFEST.json').read_text())
for name,digest in manifest.items():
    assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest, name
ledger=pd.read_csv(R/'collision_sensitivity.csv')
cluster=np.load(ROOT/'inputs/collision_inputs/cluster_test_indices.npy').reshape(-1)
assert len(cluster)==300 and len(np.unique(cluster))==300
checks=0
for corpus, rows in ledger.groupby('dataset'):
    z=np.load(R/f'{corpus}_group_assignments.npz')
    raw,y=z['full_numeric'],z['y']
    assert len(raw)==len(y)==10000
    for row in rows.itertuples(index=False):
        key='full_numeric' if row.stage=='numeric_full' else row.configuration+'__'+(row.tokenizer if row.stage=='tokenized' else row.stage)
        g=z[key]; idx=np.arange(8000,10000)
        if row.scope=='excluding_known_300_test_rows': idx=np.setdiff1d(idx,8000+cluster)
        gt,rt,yt=g[idx],raw[idx],y[idx]
        df=pd.DataFrame({'g':gt,'r':rt,'y':yt}); t=df.groupby('g').agg(n=('r','size'),u=('r','nunique'),m=('y','sum'))
        repeated=t.n>1; merged=t.u>1; mixed=(t.m>0)&(t.m<t.n)
        train=np.isin(gt,g[:6000]); val=np.isin(gt,g[6000:8000]); raw_train=np.isin(rt,raw[:6000]); n=len(idx)
        values=dict(test_rows=n,unique_full_numeric=len(np.unique(rt)),unique_inputs=len(t),collision_excess_rows=n-len(t),collision_excess_rate=1-len(t)/n,duplicate_groups=repeated.sum(),rows_in_duplicate_groups=t.loc[repeated,'n'].sum(),largest_group=t.n.max(),new_merge_groups=merged.sum(),rows_in_new_merge_groups=t.loc[merged,'n'].sum(),merged_full_vector_excess=(t.u-1).sum(),mixed_label_groups=mixed.sum(),rows_in_mixed_label_groups=t.loc[mixed,'n'].sum(),unavoidable_test_errors=np.minimum(t.m,t.n-t.m).sum(),test_rows_seen_train=train.sum(),test_rows_seen_validation=val.sum(),test_rows_seen_either=(train|val).sum(),test_rows_seen_train_rate=train.mean(),new_train_overlap_rows=(train&~raw_train).sum(),unique_test_groups_seen_train=len(np.unique(gt[train])),unique_train_inputs=len(np.unique(g[:6000])),unique_validation_inputs=len(np.unique(g[6000:8000])))
        for col,v in values.items():
            assert np.isclose(v,getattr(row,col),rtol=0,atol=1e-12),(corpus,key,row.scope,col,v,getattr(row,col))
            checks+=1
assert len(ledger)==228 and checks==5016
print(f'PASS: {len(manifest)} result hashes, {len(ledger)} ledger rows, {checks} metric comparisons. Archived group memberships, not fresh tokenization.')
