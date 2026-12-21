"""Verify archived inputs, group assignments, logits, and metrics only. Usage: python paper/verify_evidence.py /path/to/extracted/repository. Requires NumPy and pandas. No fitting, inference, tokenizer calls, or writes to the repository."""
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd

if not __debug__:
    raise SystemExit("Run without -O so all checks execute.")
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
base = root / "followup_experiments"
sens = root / "preprocessing_sensitivity"
def arrays(file):
    with np.load(file, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def partition(x):
    # Canonical group numbering by order of first occurrence.
    return pd.factorize(pd.MultiIndex.from_arrays(x.T) if x.ndim==2 else x)[0]

cluster = np.load(sens/'inputs/collision_inputs/cluster_test_indices.npy')
z = arrays(base/'prepared/plan.npz')
z.update(arrays(base/'prepared/extension.npz'))
sp = arrays(base/'inputs/verified_split.npz')
assert np.array_equal(z['original_test'], np.arange(8000,10000))
cl = np.isin(np.arange(2000),cluster)
assert cl.sum()==300 and sp["y_test"][cl].sum()==300
prov = pd.read_csv(root/'representation_audit/results/vulnerable_300_rows.csv')
assert np.array_equal(np.sort(prov.split_index),np.sort(cluster))
assert prov.device_id.nunique()==9
print("Full float32 group by subtype")
print(pd.crosstab(prov.vulnerable_raw_vector_group,prov.subtype))
raw=sp['X_test'][prov.split_index.to_numpy()]
assert np.array_equal(partition(raw),partition(prov.vulnerable_raw_vector_group.to_numpy()))
assert len(np.unique(raw[:,:40],axis=0))==1

# Trace the numerical collision from original parsed CSV precision to
# float32 and then to the selected prefix, using the preserved source rows.
source64 = arrays(root / "representation_audit/results/vulnerable_before_float32.npz")
x64 = source64["X_float64"]
assert x64.dtype == np.float64 and x64.shape == (300, 115)
assert np.array_equal(source64["test_indices"], prov.split_index.to_numpy())
assert np.array_equal(x64.astype(np.float32), raw)
assert len(np.unique(x64, axis=0)) == 300
assert len(np.unique(x64[:, :40], axis=0)) == 1
vectors, test_counts = np.unique(x64.astype(np.float32), axis=0, return_counts=True)
assert test_counts.tolist() == [162, 138]
train_counts = []
for vector in vectors:
    matches = np.all(sp["X_train"] == vector, axis=1)
    train_counts.append(np.bincount(sp["y_train"][matches].astype(int), minlength=2).tolist())
assert train_counts == [[0, 434], [0, 380]]
print("Full-vector test counts / training label counts:", test_counts.tolist(), train_counts)

# Use exact saved token IDs AND attention masks, not just numerical prefixes.
anchor = 8000 + cluster[0]
same_input = np.all(z["orig_ids"] == z["orig_ids"][anchor], axis=1) & np.all(
    z["orig_mask"] == z["orig_mask"][anchor], axis=1)
all_y = np.concatenate([sp["y_" + part] for part in ("train", "val", "test")])
assert np.array_equal(np.flatnonzero(same_input[8000:]), np.sort(cluster))
for key, expected in [
    ("original_train", [2, 814]), ("matched_train", [2, 570]), ("group_train", [0, 0]),
    ("original_val", [0, 285]), ("matched_val", [0, 285]), ("group_val", [0, 0]),
]:
    indices = z[key]
    selected = indices[same_input[indices]]
    actual = np.bincount(all_y[selected].astype(int), minlength=2).tolist()
    assert actual == expected, (key, actual, expected)
    print("Shared-input membership", key, actual)
for part in ['train','val','test']:
    x=sp['X_'+part]
    print("MI_dir and H numerically identical across 15 positions",part,np.all(x[:,:15]==x[:,15:30],axis=1).sum(),len(x))
g=arrays(sens/'results/N-BaIoT_group_assignments.npz')
assert np.array_equal(g['y'],np.concatenate([sp['y_'+s] for s in ['train','val','test']]))
for key in ['reference__serialized','reference__LLaMA','reference__Qwen']:
    v=g[key]
    ids=np.unique(v[8000+cluster])
    assert len(ids)==1
    print(key,'train, validation, test [benign, malicious]',[np.bincount(g['y'][s][v[s]==ids[0]].astype(int),minlength=2).tolist() for s in (slice(0,6000),slice(6000,8000),slice(8000,None))])
rt=arrays(sens/'results/RT-IoT2022_new_split.npz')
rg=arrays(sens/'results/RT-IoT2022_group_assignments.npz')
assert np.array_equal(rt['y'],rg['y'])
x=rt['X'][8000:]
print(rt['feature_names'][0],len(np.unique(x[:,0])))
for key,fields in [('reference',x[:,:3]),('alternate_order',x[:,15:23])]:
    print('RT',key,'distinct numeric prefixes',len(np.unique(fields,axis=0)))
    for tok in ['LLaMA','Qwen']:
        print(tok,'identical partitions',np.array_equal(partition(fields),partition(rg[key+'__'+tok][8000:])))
m=pd.read_csv(root/'results/followup/analysis/per_run_attack_metrics.csv').set_index(['mode','arm','seed','attack'])
assert m.index.is_unique and len(m)==616
seen=set()
details=[]
with tarfile.open(root/'results/followup/IDS_Analysis_Only.tar.gz','r:gz') as archive:
    for member in archive.getmembers():
        if not member.name.endswith('/metrics.json'):
            continue
        d=json.load(archive.extractfile(member))
        a=arrays(io.BytesIO(archive.extractfile(member.name[:-len('metrics.json')]+'predictions.npz').read()))
        mode='historical' if d['adapter_evaluation_only'] else 'training'
        arm=d['arm']
        key,suffix=('long','_long') if arm=='context512' else ('orig','')
        ix=a['test_pool_index']
        assert np.array_equal(ix,z['original_test']) and np.array_equal(a['y'],sp['y_test'])
        eligible=(a['y']==1)&(a['clean_logits'].argmax(1)==1)
        orig=np.column_stack((z[key+'_ids'][ix],z[key+'_mask'][ix]))
        for name in d['attacks']:
            code=(mode,arm,d['seed'],name)
            assert code not in seen
            seen.add(code)
            row=m.loc[code]
            new=np.column_stack((z[name+suffix+'_ids'],z[name+suffix+'_mask']))
            changed=np.any(orig!=new,axis=1)
            evaded=eligible & (a[name+'_logits'].argmax(1)==0)
            assert (changed&eligible).sum()==row.changed_eligible and evaded.sum()==row.evaded
            assert not np.any(evaded & ~cl) and not np.any(evaded & ~changed)
            if mode=='training' and arm=='original' and name=='historical_full_0.01':
                assert eligible.sum()==998 and len(np.unique(orig[eligible],axis=0))==699
                assert np.array_equal(changed&eligible,cl)
                assert len(np.unique(orig[cl],axis=0))==len(np.unique(new[cl],axis=0))==1
                assert changed.sum()==301
                margins=[float((a[k][cl,1]-a[k][cl,0]).mean()) for k in ['clean_logits',name+'_logits']]
                assert np.allclose(margins,[row.cluster_clean_margin,row.cluster_attacked_margin])
                details.append([d['seed'],*margins,int(evaded.sum())])
assert len(seen)==616 and len(details)==10
print(pd.DataFrame(sorted(details),columns=['seed','clean','attacked','evaded']).round(4).to_string(index=False))
m=m.reset_index()
print(pd.crosstab(m.changed_eligible>0,m.evaded))
print('No eligible change by RF family and training arm')
print(pd.crosstab(m[m.changed_eligible==0].attack,m[m.changed_eligible==0].arm))
assert (m.evaded==0).sum()==460 and (m.evaded==300).sum()==156 and (m.changed_eligible==0).sum()==304
sel=m[(m['mode']=='training')&(m.arm=='original')&m.attack.str.startswith('historical_')]
print(sel.groupby('attack').agg(nonzero=('evaded',lambda x:int((x>0).sum())),min_changed=('changed_eligible','min'),max_changed=('changed_eligible','max')))
q=pd.read_csv(root/'results/session1_main/a7_functional_equivalence.csv')
print(q[['model','window','flips_surrogate','flips_model','flips_shared','jaccard_flips']].to_string(index=False))


# Compare each companion table with the source used in the manuscript.
evidence = root / "paper" / "evidence"
def frame_check(filename, actual):
    expected = pd.read_csv(evidence / filename, dtype={"capability":str,"torch_cuda":str} if filename=="archived_environment_records.csv" else None)
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), expected, check_dtype=False,
        check_exact=False, rtol=1e-10, atol=1e-12, obj=filename
    )

counts = pd.crosstab(m.changed_eligible.gt(0), m.evaded)
assert counts.index.tolist() == [False, True] and counts.columns.tolist() == [0,300]
assert counts.to_numpy().tolist() == [[304,0],[156,156]]
assert round(100 * counts.loc[False, 0] / counts[0].sum(), 2) == 66.09
counts.columns = ["0", "300"]
frame_check("eligible_input_change_counts.csv", counts.rename_axis("eligible_input_changed").reset_index())
ref = sel[sel.attack == "historical_full_0.01"].sort_values("seed")
frame_check("third_sweep_reference_margins.csv", ref[
    ["seed","cluster_clean_margin","cluster_attacked_margin","evaded","changed_eligible"]])
assert ref.seed.nunique() == 10
# Verify the explicitly named within-session / third-sweep reversals.
s42 = pd.read_csv(root / "results/session1_main/a18_determinism.csv")
s88 = pd.read_csv(root / "results/session2_defence/a22_robust_determinism.csv")
assert len(s42) == 10 and (s42.seed == 42).all()
assert np.allclose(s42.evasion, 300/998)
assert (s42.n_flips == 300).all()
assert len(s88) == 5 and (s88.seed == 88).all() and (s88.evasion == 0).all()
assert ref.set_index("seed").loc[[42, 88], "evaded"].tolist() == [0, 300]
for family, expected in [("full",[3,2,3,8]), ("window",[4,8,10,10])]:
    for eps, n in zip(["0.01","0.02","0.05","0.10"],expected):
        v = sel[sel.attack == f"historical_{family}_{eps}"]
        assert set(v.seed) == set(ref.seed) and int((v.evaded > 0).sum()) == n
frame_check("nbaiot_flip_agreement.csv", q[
    ["model","window","flips_surrogate","flips_model","flips_shared","jaccard_flips"]])
for filename in ["rf_wilson_intervals.csv","e4_visibility_significance.csv"]:
    frame_check(filename, pd.read_csv(root/"results/session1_main"/filename))

plan = json.loads((base/"prepared/plan.json").read_text())["rf"]
records = [{"configuration": name, **plan[name]["0.01"]} for name in ["group_full","group_window"]]
frame_check("archived_disjoint_rf_calibration.csv",pd.DataFrame(records))
sessions = ["session1_main","session2_defence","session3_pgd_corrected","session_width_control"]
frame_check("archived_environment_records.csv", pd.DataFrame([
    {"session":s, **json.loads((root/"results"/s/"a0_environment.json").read_text())} for s in sessions]))
assert pd.crosstab(prov.vulnerable_raw_vector_group,prov.subtype).loc[
    [0,1],["gafgyt.tcp","gafgyt.udp"]].to_numpy().tolist()==[[5,157],[138,0]]
for part, n in [("train",5997),("val",2000),("test",2000)]:
    a = sp["X_"+part]
    assert np.all(a[:,:15]==a[:,15:30],axis=1).sum() == n
for key, expected in [("serialized",[[2,814],[0,285],[0,300]]),
                      ("LLaMA",[[2,814],[0,285],[0,300]]),("Qwen",[[20,814],[15,285],[6,300]])]:
    v = g["reference__"+key]
    member = v == v[8000+cluster[0]]
    assert [np.bincount(g["y"][s][member[s]].astype(int),minlength=2).tolist()
            for s in (slice(0,6000),slice(6000,8000),slice(8000,None))] == expected
assert len(np.unique(x[:,0]))==1910
for key, fields, n in [("reference",x[:,:3],1993),("alternate_order",x[:,15:23],77)]:
    prefix = partition(fields)
    assert len(np.unique(prefix)) == n
    for tok in ["LLaMA","Qwen"]:
        assert np.array_equal(prefix, partition(rg[key+"__"+tok][8000:]))
print("PASS: Descriptive checks passed for all 616 evaluations, seven companion tables, source-precision stages, shared-input membership, and seed-42/88 reversals.")

