"""Replay the archived RF representation-audit computations on CPU."""
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
R=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('historical_scale',R/'code/cell_A2_scale_aware.py'); m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=None);args=ap.parse_args()
    a=R/'representation_audit/results';z=np.load(a/'verified_split.npz',allow_pickle=False);X=z['X_test'];y=z['y_test'];saved=np.load(a/'reconstructed_attacks.npz',allow_pickle=False);f=np.load(R/'results/session2_defence/a26_flip_sets.npz',allow_pickle=False)['rf_seed11__vulnerable'];scale,_=m.ex_feature_scales(X,'prop');out={}
    for tag,k,seed in [('full_rf42',115,42),('window_rf11',10,11)]:
        model=RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=1).fit(z['X_train'][:,:k],z['y_train'])
        mask=np.ones(k,bool);g=m.ex_rf_grad_sign_scaled(X[:,:k],model,mask,scale[:,:k],1e-5);adv=X.copy();adv[:,:k]=m.ex_fgsm_scaled(X[:,:k],g,.01,mask,X.min(0)[:k],X.max(0)[:k],scale[:,:k]);pc=model.predict(X[:,:k]);pa=model.predict(adv[:,:k]);eligible=(y==1)&(pc==1);success=eligible&(pa==0)
        out[tag]={'clean_accuracy':float((pc==y).mean()),'eligible':int(eligible.sum()),'evaded':int(success.sum()),'matches_archived_failure_set':bool(np.array_equal(np.flatnonzero(success),f)),'matches_archived_attack_bytes':bool(adv.dtype == saved[tag+'_adv'].dtype and adv.shape == saved[tag+'_adv'].shape and adv.tobytes() == saved[tag+'_adv'].tobytes()),'sha256':hashlib.sha256(adv.tobytes()).hexdigest()}
    print(json.dumps(out,indent=2));
    if args.output:args.output.write_text(json.dumps(out,indent=2)+'\n')
    if not all(v['matches_archived_failure_set'] and v['matches_archived_attack_bytes'] for v in out.values()):
        raise RuntimeError('RF replay differs; compare runtime versions, do not overwrite archived outputs.')
if __name__=='__main__':main()
