"""Reproduce the exploratory 73-feature screen from the user-supplied Astra HTML.
No raw weights are loaded or inference performed. Requires numpy and pandas.
Usage: python statistical_analysis/weight_screen.py\nOptional original HTML may be passed as the first argument.
"""
import argparse, itertools, json, re
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parents[1]/"results/followup/weight_statistics.json")
p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"reproduced/weight_screen_73.csv")
args=p.parse_args()
text=args.source.read_text()
d=json.loads(re.search(r'<script type="application/json" id="payload">(.*?)</script>', text, re.S).group(1) if args.source.suffix.lower()==".html" else text)
runs=pd.DataFrame(d["runs"])
assert len(runs)==42 and runs.run.nunique()==42
updates=pd.DataFrame(d["lora_updates"]).pivot(index="run", columns=["layer","module"], values="delta_frobenius_norm")
updates.columns=[f"layer_{l}_{m}" for l,m in updates.columns]
features=["weight_l2","weight_l1","weight_min","weight_max","lora_delta_total_frobenius","head_row0_l2","head_row1_l2","head_row_cosine","head_difference_l2"]
allruns=runs.set_index("run")[["arm","seed","primary_row_asr"]+features].join(updates)
cols=features+list(updates.columns)
orig=allruns[allruns.arm=="original"].sort_values("seed")
X=orig[cols].to_numpy()
Y=(orig.primary_row_asr>0).to_numpy()
assert X.shape==(10,73) and Y.sum()==3 and np.isfinite(X).all()
def separates(y):
    pos,neg=X[y],X[~y]
    return (pos.min(axis=0)>neg.max(axis=0)) | (neg.min(axis=0)>pos.max(axis=0))
obs=separates(Y)
n=0
for idx in itertools.combinations(range(10),3):
    yy=np.zeros(10,bool)
    yy[list(idx)]=True
    n+=bool(separates(yy).any())
print("Separators:",[c for c,v in zip(cols,obs) if v])
print("Family-wise exact permutation probability:",n/120)
rows=[]
for c,v in zip(cols,obs):
    neg,pos=orig.loc[~Y,c],orig.loc[Y,c]
    row=dict(feature=c,zero_min=neg.min(),zero_max=neg.max(),nonzero_min=pos.min(),nonzero_max=pos.max(),separates_original=bool(v))
    if v:
        greater=pos.min()>neg.max()
        threshold=(pos.min()+neg.max())/2 if greater else (pos.max()+neg.min())/2
        row.update(threshold=threshold,nonzero_if="greater" if greater else "less")
        for arm in ["matched","context512","fp16"]:
            a=allruns[allruns.arm==arm]
            pred=a[c]>threshold if greater else a[c]<threshold
            row[arm+"_accuracy"]=float((pred==(a.primary_row_asr>0)).mean())
    rows.append(row)
args.out.parent.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(args.out,index=False)
