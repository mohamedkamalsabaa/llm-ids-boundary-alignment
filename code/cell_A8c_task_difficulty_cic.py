# Task difficulty audit (CICIoT2023)
import numpy as np, pandas as pd, json, time
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

print("=" * 78)
print("A8c — TASK DIFFICULTY AUDIT (CICIoT2023, visible feature space)")
print("=" * 78)

a8c_t0 = time.time()
a8c_Xtr, a8c_ytr = np.asarray(X_c_train, dtype=np.float32), np.asarray(y_c_train)
a8c_Xte, a8c_yte = np.asarray(X_c_test,  dtype=np.float32), np.asarray(y_c_test)
_a8c_src = (e1c_visibility if "e1c_visibility" in globals()
            else a5c_vis if "a5c_vis" in globals() else None)
assert _a8c_src is not None, "run Cell A5c (or Cell C) first"
a8c_k = int(min(r["visible_min"] for r in _a8c_src.values()))
print(f"\n  visible window: features[0:{a8c_k}]   "
      f"train={len(a8c_ytr)}  test={len(a8c_yte)}")
print(f"  class balance (test): benign={(a8c_yte == 0).mean():.3f}  "
      f"attack={(a8c_yte == 1).mean():.3f}")

a8c_ladder = [
    ("majority class",            None),
    ("decision stump (depth 1)",  DecisionTreeClassifier(max_depth=1, random_state=42)),
    ("decision tree (depth 2)",   DecisionTreeClassifier(max_depth=2, random_state=42)),
    ("decision tree (depth 3)",   DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("logistic regression",       make_pipeline(StandardScaler(),
                                                LogisticRegression(max_iter=2000))),
    ("random forest (100)",       RandomForestClassifier(n_estimators=100,
                                                         random_state=42, n_jobs=-1)),
]

print(f"\n  {'classifier':<28}{'acc':>9}{'f1':>9}{'gap to RF':>12}")
print("  " + "-" * 58)
a8c_rows = []
_ceiling = None
for _tag, _clf in a8c_ladder:
    if _clf is None:
        _maj = int(np.bincount(a8c_ytr).argmax())
        _p   = np.full_like(a8c_yte, _maj)
    else:
        _clf.fit(a8c_Xtr[:, :a8c_k], a8c_ytr)
        _p = _clf.predict(a8c_Xte[:, :a8c_k])
    _acc = float(accuracy_score(a8c_yte, _p))
    _f1  = float(f1_score(a8c_yte, _p, zero_division=0))
    if _tag.startswith("random forest"):
        _ceiling = _acc
    a8c_rows.append({"classifier": _tag, "acc": _acc, "f1": _f1})
    print(f"  {_tag:<28}{_acc:>9.4f}{_f1:>9.4f}"
          f"{'' if _ceiling is None else f'{_acc - _ceiling:>+12.4f}'}")

for _r in a8c_rows:
    _r["gap_to_rf"] = _r["acc"] - _ceiling

# What the stump actually uses
_stump = DecisionTreeClassifier(max_depth=1, random_state=42).fit(
    a8c_Xtr[:, :a8c_k], a8c_ytr)
_fi   = _stump.feature_importances_
_j    = int(np.argmax(_fi))
_thr  = float(_stump.tree_.threshold[0])
print(f"\n  The depth-1 rule: '{feature_names_cic[_j]}' <= {_thr:.4g}")
print(f"  It alone reaches {a8c_rows[1]['acc']:.4f} against a ceiling of {_ceiling:.4f}.")

# How much of the forest's decision rests on how few features
_rf = RandomForestClassifier(n_estimators=100, random_state=42,
                             n_jobs=-1).fit(a8c_Xtr[:, :a8c_k], a8c_ytr)
_imp = _rf.feature_importances_
_ord = np.argsort(_imp)[::-1]
_depths = [t.get_depth() for t in _rf.estimators_]
print(f"\n  Forest feature importance within the visible window:")
for _i in _ord:
    print(f"    {feature_names_cic[_i]:<34} {_imp[_i]:.4f}"
          f"   cumulative {_imp[_ord][:list(_ord).index(_i)+1].sum():.4f}")
print(f"  Tree depth: median={int(np.median(_depths))}  max={int(max(_depths))}")

a8c_df = pd.DataFrame(a8c_rows)
a8c_df.to_csv("/kaggle/working/a8c_task_difficulty_cic.csv", index=False)

# Verdict
print("\n" + "=" * 78)
print("A8c VERDICT")
print("=" * 78)
_stump_acc = a8c_rows[1]["acc"]
_d2_acc    = a8c_rows[2]["acc"]
_gap_stump = _ceiling - _stump_acc

if _gap_stump <= 0.01:
    _v = "near-degenerate"
    print(f"  A single threshold on one feature reaches {_stump_acc:.4f}, within")
    print(f"  {_gap_stump:.4f} of the hundred-tree ceiling. The task as sampled here")
    print("  does not require capacity, so agreement between a large model and a")
    print("  small one carries no information about their relative ability, and")
    print("  neither does a comparison of their accuracies. Behaviour under")
    print("  perturbation can still be measured on the same inputs.")
    print("  This limitation applies to any study using this corpus in this")
    print("  sampling regime and should be stated as a property of the benchmark.")
elif _gap_stump <= 0.05:
    _v = "low complexity"
    print(f"  One threshold reaches {_stump_acc:.4f} and depth-2 reaches {_d2_acc:.4f},")
    print(f"  against a ceiling of {_ceiling:.4f}. The task needs little capacity, so")
    print("  accuracy comparisons between model families are weakly informative;")
    print("  report the ladder so the reader can calibrate them.")
else:
    _v = "non-trivial"
    print(f"  Simple rules fall well short: one threshold reaches {_stump_acc:.4f}")
    print(f"  against a ceiling of {_ceiling:.4f}, a gap of {_gap_stump:.4f}. The task")
    print("  does require capacity, which makes the identical predictions found in")
    print("  A7 a sample-level comparison of predictions and failure sets.")

with open("/kaggle/working/a8c_task_difficulty_cic.json", "w") as _f:
    json.dump({"window": a8c_k, "ladder": a8c_rows, "ceiling": _ceiling,
               "stump_feature": feature_names_cic[_j], "stump_threshold": _thr,
               "forest_importances": {feature_names_cic[i]: float(_imp[i])
                                      for i in _ord},
               "tree_depth_median": int(np.median(_depths)),
               "verdict": _v}, _f, indent=2)
print(f"\n  Saved -> a8c_task_difficulty_cic.csv / .json")
print(f"A8 completed in {(time.time() - a8c_t0)/60:.1f} min")
