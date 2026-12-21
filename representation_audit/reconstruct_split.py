"""Audit-only reconstruction; never writes into the supplied research repository.

Memory optimization: sample global row indices first, then parse each entire CSV
with the original pd.read_csv defaults and retain the selected rows. The numeric
operations, RNG draws, file/column order, float32 cast, and sklearn splits match
notebooks/defence_and_controls.ipynb cell 5. Archived hashes are mandatory gates.
"""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype=np.float32).tobytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True);ap.add_argument('--repo',required=True)
    ap.add_argument('--out',required=True);a=ap.parse_args()
    data,repo,out=Path(a.data),Path(a.repo),Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    skip={'data_summary.csv','device_info.csv','features.csv'}
    files=sorted(p for p in data.rglob('*.csv') if p.name not in skip)
    summary=pd.read_csv(data/'data_summary.csv');summary.columns=summary.columns.str.strip()
    manifest=[]
    for f in files:
        h=hashlib.sha256();n=0;last=b''
        with f.open('rb') as fp:
            for b in iter(lambda:fp.read(8*1024*1024),b''):
                n+=b.count(b'\n');last=b[-1:];h.update(b)
        n+=int(last not in (b'',b'\n'));n-=1
        declared=int(summary.loc[summary['File Name']==f.name,'Data Count'].iloc[0])
        assert n==declared,(f,n,declared)
        manifest.append(dict(path=str(f.relative_to(data)),rows=n,sha256=h.hexdigest(),
                             bytes=f.stat().st_size,label=0 if 'benign' in f.name.lower() else 1))
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    sizes=np.array([m['rows'] for m in manifest],dtype=np.int64)
    starts=np.r_[0,np.cumsum(sizes[:-1])]
    y_full=np.repeat(np.array([m['label'] for m in manifest],dtype=np.int64),sizes)
    np.random.seed(42)
    idx_n=np.random.choice(np.where(y_full==0)[0],min(5000,(y_full==0).sum()),replace=False)
    idx_a=np.random.choice(np.where(y_full==1)[0],min(5000,(y_full==1).sum()),replace=False)
    idx=np.random.permutation(np.concatenate([idx_n,idx_a]))
    y=y_full[idx]
    file_idx=np.searchsorted(starts[1:],idx,side='right')
    X=None;names=None
    for fi,f in enumerate(files):
        # No dtype shortcut or row-level parser: preserve original CSV parser.
        frame=pd.read_csv(f)
        assert len(frame)==sizes[fi]
        if names is None:
            names=list(frame.columns);X=np.empty((len(idx),len(names)),dtype=np.float32)
        assert list(frame.columns)==names,('column order mismatch',f)
        values=frame.values.astype(np.float32)
        pos=np.flatnonzero(file_idx==fi)
        X[pos]=values[idx[pos]-starts[fi]]
        if fi%10==0:print(f'Parsed {fi+1}/{len(files)} CSVs',flush=True)
        del frame,values
    assert X.shape==(10000,115) and np.isfinite(X).all()
    X_tmp,X_test,y_tmp,y_test=train_test_split(X,y,test_size=.20,stratify=y,random_state=42)
    X_train,X_val,y_train,y_val=train_test_split(X_tmp,y_tmp,test_size=.25,stratify=y_tmp,random_state=42)
    tmp_pos,test_pos=train_test_split(np.arange(len(X)),test_size=.20,stratify=y,random_state=42)
    train_pos,val_pos=train_test_split(tmp_pos,test_size=.25,stratify=y_tmp,random_state=42)
    assert np.array_equal(X_train,X[train_pos]) and np.array_equal(X_test,X[test_pos])
    refs=json.loads((repo/'results/session2_defence/preflight_5090.json').read_text())
    hashes={k:array_sha(v) for k,v in [('X_train',X_train),('X_test',X_test),('y_test',y_test)]}
    gates={k:hashes[k][:16]==refs[k] for k in hashes}
    record=dict(hashes=hashes,archived_hash_matches=gates,
                source_rows=len(y_full),source_csv_count=len(files),
                source_label_counts=np.bincount(y_full).tolist(),
                runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__),
                split_counts=dict(train=len(X_train),validation=len(X_val),test=len(X_test)))
    (out/'reconstruction.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2),flush=True)
    assert all(gates.values()),'Historical split mismatch: do not map archived failure indices.'
    np.savez_compressed(out/'verified_split.npz',X_train=X_train,X_val=X_val,X_test=X_test,
                        y_train=y_train,y_val=y_val,y_test=y_test,feature_names=np.array(names))
    devices=pd.read_csv(data/'device_info.csv').set_index('DeviceID')['DeviceName'].to_dict()
    groups=[]
    for split,positions in [('train',train_pos),('validation',val_pos),('test',test_pos)]:
        for split_i,position in enumerate(positions):
            fi=int(file_idx[position]);parts=files[fi].name.split('.')
            groups.append(dict(split=split,split_index=split_i,source_csv=files[fi].name,
                               source_row_zero_based=int(idx[position]-starts[fi]),
                               source_global_row_zero_based=int(idx[position]),
                               device_id=int(parts[0]),device_name=devices[int(parts[0])],
                               family=parts[1],subtype='.'.join(parts[1:-1]),label=int(y[position])))
    pd.DataFrame(groups).to_csv(out/'split_provenance.csv',index=False)

if __name__=='__main__':main()
