# Is the fragile set the surrogate's own?
import numpy as np, json, os
from sklearn.ensemble import RandomForestClassifier

print("=" * 78)
print("A27 — IS THE FRAGILE SET THE SURROGATE'S OWN?")
print("=" * 78)

A27_EPS = globals().get("A26_EPS", globals().get("A13_EPS", 0.01))
A27_REL = globals().get("A26_REL", globals().get("e1_REL_DELTA", 1e-5))
K = int(globals().get("A25_K_LLAMA", globals().get("A25_K", 10)))

_f = "/kaggle/working/a26_flip_sets.npz"
assert os.path.exists(_f), "run A26 first; it writes the flipped sets this cell reads"
a27_z = np.load(_f)
print(f"\n  window: {K} features")
print(f"  flip-set file holds {len(a27_z.files)} entries")

# A27.1 The surrogate's own targeted failures under the same attack
a27_X, a27_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a27_scales, _ = ex_feature_scales(a27_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a27_mask = np.ones(K, dtype=bool)

a27_sur = RandomForestClassifier(n_estimators=100, random_state=11,
                                 n_jobs=-1).fit(X_train[:, :K], y_train)
a27_grad = ex_rf_grad_sign_scaled(a27_X[:, :K], a27_sur, a27_mask,
                                  a27_scales[:, :K], A27_REL)
a27_Xw = ex_fgsm_scaled(a27_X[:, :K], a27_grad, A27_EPS, a27_mask,
                        a27_X.min(0)[:K], a27_X.max(0)[:K], a27_scales[:, :K])
a27_Xadv = a27_X.copy()
a27_Xadv[:, :K] = a27_Xw

a27_pc = a27_sur.predict(a27_X[:, :K])
a27_pa = a27_sur.predict(a27_Xw)

a27_clean = globals().get("a21_clean", {})
if "vulnerable" not in a27_clean:
    _m, _t = a21_models["vulnerable"]
    a27_clean["vulnerable"] = ex_predict(_m, _t, a27_X, rows_to_prompts)

# Targeted evasion is defined only on clean-correct attack samples
a27_eligible = (a27_y == 1) & (np.asarray(a27_clean["vulnerable"]) == 1)
N = int(a27_eligible.sum())
assert N == 998, f"expected N=998, got {N}"

a27_sur_flips = np.flatnonzero(a27_eligible & (a27_pc == 1) & (a27_pa == 0))
print(f"  surrogate (rf_seed11 on {K} features) flips "
      f"{len(a27_sur_flips)} targeted samples")
print(f"  targeted-evasion candidate universe: {N} samples")

# Descriptive row-level overlap only (final manuscript, Sec. III-D).
a27_rows = []
for tag in ("robust", "vulnerable"):
    target = set(map(int, a27_z[f"rf_seed11__{tag}"]))
    # A26 stores all prediction flips, so restrict to clean-correct malicious rows.
    if tag not in a27_clean:
        model, tok = a21_models[tag]
        a27_clean[tag] = ex_predict(model, tok, a27_X, rows_to_prompts)
    eligible = (a27_y == 1) & (np.asarray(a27_clean[tag]) == 1)
    target = {i for i in target if eligible[i]}
    surrogate = set(map(int, a27_sur_flips))
    union = surrogate | target
    a27_rows.append(dict(adapter=tag, surrogate_count=len(surrogate), target_count=len(target),
                         shared=len(surrogate & target), jaccard=len(surrogate & target)/len(union) if union else None))
print(a27_rows)
with open("/kaggle/working/a27_descriptive_overlap.json", "w") as f:
    json.dump(a27_rows, f, indent=2)
