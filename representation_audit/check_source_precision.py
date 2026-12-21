"""Distinguish source-file repetition from loss during float32 preprocessing."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
data,out=Path(a.data),Path(a.out)
rows=pd.read_csv(out/'vulnerable_300_rows.csv').reset_index(drop=True)
X=np.empty((len(rows),115),dtype=np.float64);line_hash=['']*len(rows)
for filename,part in rows.groupby('source_csv'):
    frame=pd.read_csv(data/filename)
    X[part.index]=frame.iloc[part.source_row_zero_based.to_numpy()].to_numpy(dtype=np.float64)
    want=dict(zip(part.source_row_zero_based.to_list(),part.index.to_list()))
    with (data/filename).open('rb') as f:
        next(f)
        for local,line in enumerate(f):
            if local in want:line_hash[want[local]]=hashlib.sha256(line.rstrip(b'\r\n')).hexdigest()
    assert all(line_hash[i] for i in part.index)
z=np.load(out/'verified_split.npz');assert np.array_equal(X.astype(np.float32),z['X_test'][rows.split_index])
u,c=np.unique(X,axis=0,return_counts=True)
result=dict(raw_csv_line_unique_count=len(set(line_hash)),
            pandas_float64_unique_115=len(u),pandas_float64_unique_first40=len(np.unique(X[:,:40],axis=0)),
            varying_features_before_float32=[str(z['feature_names'][i]) for i in np.flatnonzero(np.any(X!=X[0],axis=0))],
            all_cast_rows_match_verified_test=True,
            numeric_unique_group_sizes=sorted(c.tolist(),reverse=True),
            explanation='Exact numeric uniqueness uses the original pandas CSV parsing, before its float32 cast; line hashes separately compare source text.')
(out/'source_precision_checks.json').write_text(json.dumps(result,indent=2))
np.savez_compressed(out/'vulnerable_before_float32.npz',X_float64=X,test_indices=rows.split_index.to_numpy())
rows['raw_csv_line_sha256']=line_hash
rows[['split_index','source_csv','source_row_zero_based','raw_csv_line_sha256']].to_csv(out/'vulnerable_source_line_hashes.csv',index=False)
print(json.dumps(result,indent=2))
