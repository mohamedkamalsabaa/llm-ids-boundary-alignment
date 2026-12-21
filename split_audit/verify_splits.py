"""Check the repeated-split claims against the original group IDs. No notebook execution."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError('Enable Python assertions to run this verifier.')
here = Path(__file__).resolve().parent
source = here.parent / 'preprocessing_sensitivity'
outputs = here / 'results'
p = json.loads((outputs / 'protocol.json').read_text())
q = json.loads((here / 'protocol_local.json').read_text())
assert {k for k in p.keys() | q.keys() if p.get(k) != q.get(k)} == {'python', 'numpy', 'pandas'}
assert p['seeds'] == list(range(1000, 1100))
assert p['corpus_ids'] == {'N-BaIoT': 0, 'CICIoT2023': 1, 'RT-IoT2022': 2}
assert len(p['outputs']) == 7 and len(p['inputs']) == 5
for name, digest in p['outputs'].items():
    assert hashlib.sha256((outputs / name).read_bytes()).hexdigest() == digest, name
for name, digest in p['inputs'].items():
    directory = 'inputs/collision_inputs' if name.endswith('.npy') else 'results'
    assert hashlib.sha256((source / directory / name).read_bytes()).hexdigest() == digest, name
def read(name):
    return pd.read_csv(outputs / (name + '.csv'))
runs = read('split_metrics').set_index(['dataset','seed','tokenizer','configuration'],verify_integrity=True)
fingerprints = read('split_fingerprints').set_index(['dataset','seed'],verify_integrity=True)
outside = read('nbaiot_outside_reference_group').set_index('seed',verify_integrity=True)
group = read('nbaiot_reference_group').set_index('seed',verify_integrity=True)
assert len(runs) == 8400 and len(fingerprints) == 300
assert len(group) == len(outside) == 100
original = np.load(source / 'inputs/collision_inputs/cluster_test_indices.npy', allow_pickle=False).ravel()
# A numeric vector belongs to a single group in each deterministic representation.
# Count distinct full vectors within each group by visiting each once.
def count_merges(ids, raw_codes):
    possible = np.bincount(ids)
    distinct = np.bincount(ids[np.unique(raw_codes,return_index=True)[1]], minlength=len(possible))
    return possible[distinct > 1].sum(), np.count_nonzero(possible)
pairs = {}
for corpus, ci in p['corpus_ids'].items():
    with np.load(source / 'results' / (corpus + '_group_assignments.npz'), allow_pickle=False) as z:
        y, raw = z['y'], z['full_numeric']
        keys = [(t, k) for t in ['LLaMA','Qwen'] for k in ['reference','alternate_order']]
        labels = {(t,k):z[k+'__'+t] for t,k in keys}
    for g in labels.values():
        assert len(np.unique(np.stack([g,raw],axis=1),axis=0)) == len(np.unique(raw))
    if ci == 0:
        llama_ids = labels['LLaMA','reference']
        known = llama_ids == llama_ids[8000+original[0]]
        assert np.array_equal(np.flatnonzero(known[8000:]),np.sort(original))
        assert known.sum()==1401
    samples = [np.flatnonzero(y==cls) for cls in [0,1]]
    for seed in p['seeds']:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,ci])))
        parts = [np.split(rng.permutation(s),[3000,4000]) for s in samples]
        tr,va,te = [rng.permutation(np.concatenate(pair)) for pair in zip(*parts)]
        idx = np.concatenate([tr,va,te]).astype('<i8')
        assert len(np.unique(idx)) == len(idx) == 10000
        assert hashlib.sha256(idx.tobytes()).hexdigest() == fingerprints.loc[(corpus,seed),'indices_sha256']
        for (tokenizer,cfg),g in labels.items():
            r = runs.loc[(corpus,seed,tokenizer,cfg)]
            merged,unique = count_merges(g[te],raw[te])
            assert r.test_rows == 2000 and r.rows_in_new_merge_groups == merged and r.unique_inputs == unique
            assert np.isclose(r.merge_pct,merged/20)
            seen = np.isin(g[te],g[tr]) & ~np.isin(raw[te],raw[tr])
            assert seen.sum() == r.new_train_overlap_rows
        if ci == 0:
            sub = te[~known[te]]
            row = outside.loc[seed]
            assert group.loc[seed,'test_malicious'] == y[te][known[te]].sum()
            assert row.test_rows == len(sub) and row.rows_in_new_merge_groups == count_merges(llama_ids[sub],raw[sub])[0]
            assert np.isclose(row.merge_pct,100*row.rows_in_new_merge_groups/len(sub))
    for tok in ['LLaMA','Qwen']:
        s = runs.xs((corpus,tok), level=['dataset','tokenizer']).merge_pct.unstack()
        delta = s.alternate_order - s.reference
        pairs[corpus,tok] = [delta.mean(),(delta>0).sum(),(delta<0).sum(),(delta==0).sum()]
expected = [[-.1485,0,77,23],[-2.655,0,100,0],[24.348,100,0,0],[39.4375,100,0,0],[97.4175,100,0,0],[97.4255,100,0,0]]
np.testing.assert_allclose(list(pairs.values()), expected,atol=1e-9,rtol=0)
assert (group.test_malicious.min(),group.test_malicious.max(),group.test_malicious.mean())==(247,326,279.85)
assert (outside.merge_pct>0).all() and round(outside.merge_pct.mean(),2)==.71
print(pd.DataFrame.from_dict(pairs,orient='index',columns=['Mean change (pp)','Higher','Lower','Tied']))
print('PASS | 7 CSV hashes, 300 partitions, 1,200 reference/order rows, 100 exclusion checks.')
