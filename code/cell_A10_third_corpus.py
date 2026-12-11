# Third corpus: loading and the classical half of the confirmatory test
import numpy as np, pandas as pd, json, os, glob, gc, time, itertools
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, IsolationForest)
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

print("=" * 78)
print("A10 — THIRD CORPUS: loading and classical confirmatory test")
print("=" * 78)

a10_t0 = time.time()

# A10.0 Configuration
T_NAME       = "RT-IoT2022"  # Used in tables and filenames
T_PATH       = os.environ.get("RT_IOT2022_PATH", "/kaggle/input/<dataset>/<file>.csv")  # Csv, or a directory of csvs
T_LABEL_COL  = None  # None = infer (last column, or one named label/class/attack/type)
T_BENIGN     = ["MQTT_Publish", "Thing_Speak", "Wipro_bulb"]  # None = infer; a string; or a LIST of labels when
                           # The corpus names benign traffic by service/device rather than with a word meaning
T_N_PER_CLASS = 5000  # Matches the sampling used for the other two corpora

# A10.1 Load
assert not T_PATH.startswith("/kaggle/input/<"), \
    "set T_PATH (and the other entries under A10.0) before running this cell"

if os.path.isdir(T_PATH):
    _files = sorted(glob.glob(os.path.join(T_PATH, "**/*.csv"), recursive=True))
    assert _files, f"no csv found under {T_PATH}"
    print(f"\n  reading {len(_files)} csv file(s) from a directory")
    t_df = pd.concat([pd.read_csv(f, low_memory=False) for f in _files],
                     ignore_index=True)
else:
    t_df = pd.read_csv(T_PATH, low_memory=False)
print(f"  raw shape: {t_df.shape[0]:,} rows x {t_df.shape[1]} columns")

# Label column
if T_LABEL_COL is None:
    _cands = [c for c in t_df.columns
              if str(c).strip().lower() in
              ("label", "class", "attack", "attack_type", "type", "category",
               "target", "Attack_type".lower())]
    T_LABEL_COL = _cands[0] if _cands else t_df.columns[-1]
print(f"  label column: '{T_LABEL_COL}'")
_counts = t_df[T_LABEL_COL].astype(str).value_counts()
print(f"  distinct labels: {len(_counts)}")
for _v, _n in _counts.head(12).items():
    print(f"    {str(_v)[:44]:<46} {_n:>10,}")
if len(_counts) > 12:
    print(f"    ... and {len(_counts) - 12} more")

# Benign value
if T_BENIGN is None:
    _b = [v for v in _counts.index
          if any(k in str(v).lower() for k in
                 ("normal", "benign", "legit", "background"))]
    assert _b, (
        "No label name implies legitimate traffic, so it cannot be inferred. "
        "Some corpora label benign traffic by the service or device that "
        "produced it. Set T_BENIGN to the list of such labels, taken from the "
        f"dataset documentation. Labels present: {list(_counts.index)[:20]}")
    T_BENIGN = _b

# Accept a single label or a list of them
t_benign_set = {str(v) for v in
                (T_BENIGN if isinstance(T_BENIGN, (list, tuple, set)) else [T_BENIGN])}
_missing = t_benign_set - set(_counts.index.astype(str))
assert not _missing, f"these benign labels are not present in the data: {_missing}"
_n_benign = int(sum(_counts.get(b, 0) for b in t_benign_set))
print(f"  benign labels ({len(t_benign_set)}): {sorted(t_benign_set)}")
print(f"  benign rows: {_n_benign:,}  ({_n_benign/len(t_df)*100:.1f}%)")
assert 0 < _n_benign < len(t_df), "the benign set is empty or covers everything"
if _n_benign / len(t_df) > 0.95 or _n_benign / len(t_df) < 0.05:
    print("  [warning] one class holds over 95% of the rows. Confirm the benign")
    print("            set is right before continuing — an inverted assignment")
    print("            produces plausible-looking numbers with every conclusion")
    print("            reversed.")

# Binary target, matching the CICIoT2023 treatment
t_y_all = (~t_df[T_LABEL_COL].astype(str).isin(t_benign_set)).astype(int).values
t_family_all = t_df[T_LABEL_COL].astype(str).values

# Leakage audit
_ID_PATTERNS = ("no", "id", "index", "idx", "row", "rowid", "sr", "srno",
                "s.no", "unnamed: 0", "#")
_id_cols = [c for c in t_df.columns
            if c != T_LABEL_COL and str(c).strip().lower() in _ID_PATTERNS]
if _id_cols:
    print(f"\n  removing identifier column(s): {_id_cols}")
    print("    A sequential counter separates classes whenever the file is")
    print("    grouped by label, which is the usual layout. It is not a feature.")
    t_df = t_df.drop(columns=_id_cols)

# Numeric features only, cleaned exactly as the other corpora are
t_feat_cols = [c for c in t_df.columns if c != T_LABEL_COL]
t_X_all = t_df[t_feat_cols].apply(pd.to_numeric, errors="coerce")
_dropped = [c for c in t_feat_cols if t_X_all[c].isna().all()]
if _dropped:
    print(f"  dropping {len(_dropped)} non-numeric column(s): {_dropped}")
    print("    These are categorical (protocol, service, and similar). The other")
    print("    two corpora are numeric throughout, so they are excluded to keep")
    print("    the serialisation identical. Note in the manuscript that this")
    print("    withholds information a categorical-aware model could use.")
    t_X_all = t_X_all.drop(columns=_dropped)
feature_names_t = list(t_X_all.columns)
t_X_all = np.nan_to_num(t_X_all.values.astype(np.float32),
                        nan=0.0, posinf=1e6, neginf=-1e6)
print(f"  usable features: {len(feature_names_t)}")

# Balanced sample
print("\n  screening individual features for near-perfect separation ...")
_leaky = []
_scr_n = min(20000, len(t_y_all))
_scr_i = np.random.RandomState(0).choice(len(t_y_all), _scr_n, replace=False)
for _j, _c in enumerate(feature_names_t):
    _s = DecisionTreeClassifier(max_depth=1, random_state=0)
    _col = t_X_all[_scr_i, _j:_j+1]
    _s.fit(_col, t_y_all[_scr_i])
    _a = float(accuracy_score(t_y_all[_scr_i], _s.predict(_col)))
    if _a >= 0.98:
        _leaky.append((_c, _a))
if _leaky:
    print(f"  [warning] {len(_leaky)} feature(s) separate the classes at >= 0.98 alone:")
    for _c, _a in sorted(_leaky, key=lambda x: -x[1])[:10]:
        print(f"      {str(_c)[:40]:<42} {_a:.4f}")
    print("    Decide deliberately whether each is a legitimate detection signal")
    print("    or an artefact of how the capture was assembled, and record the")
    print("    decision. If they are kept, the reported ceiling describes a task")
    print("    that one threshold already solves.")
else:
    print("  no single feature reaches 0.98 on its own.")

_rng = np.random.RandomState(42)
_idx = []
for _c in (0, 1):
    _pool = np.flatnonzero(t_y_all == _c)
    assert len(_pool) >= 100, f"class {_c} has only {len(_pool)} rows"
    _take = min(T_N_PER_CLASS, len(_pool))
    _idx.append(_rng.choice(_pool, _take, replace=False))
    if _take < T_N_PER_CLASS:
        print(f"  [note] class {_c}: only {_take:,} rows available")
_idx = np.concatenate(_idx); _rng.shuffle(_idx)
t_X, t_y, t_family = t_X_all[_idx], t_y_all[_idx], t_family_all[_idx]
del t_df, t_X_all, t_y_all; gc.collect()

X_t_tmp, X_t_test, y_t_tmp, y_t_test, fam_t_tmp, fam_t_test = train_test_split(
    t_X, t_y, t_family, test_size=0.20, stratify=t_y, random_state=42)
X_t_train, X_t_val, y_t_train, y_t_val, fam_t_train, fam_t_val = train_test_split(
    X_t_tmp, y_t_tmp, fam_t_tmp, test_size=0.25, stratify=y_t_tmp, random_state=42)
N_FEAT_T = min(40, len(feature_names_t))

def to_prompt_t(row):
    pairs = ', '.join(f'{feature_names_t[i]}={row[i]:.3f}' for i in range(N_FEAT_T))
    return f'Classify IoT network traffic as Normal or Anomaly. Network features: {pairs}'

def rows_to_prompts_t(X_arr):
    return [to_prompt_t(r) for r in X_arr]

print(f"\n  splits: train={len(y_t_train)}  val={len(y_t_val)}  test={len(y_t_test)}")
print(f"  test balance: benign={(y_t_test == 0).mean():.3f}")
print(f"  prompt serialises the first {N_FEAT_T} features")
print(f"  sample prompt: {to_prompt_t(X_t_test[0])[:78]}...")

# A10.2 Difficulty ladder (full feature space and a 7-11 feature window) ─
print("\n" + "-" * 78)
print("A10.2  Difficulty ladder (full feature space)")
print("-" * 78)
a10_ladder = [
    ("majority class",           None),
    ("decision stump (depth 1)", DecisionTreeClassifier(max_depth=1, random_state=42)),
    ("decision tree (depth 3)",  DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("logistic regression",      make_pipeline(QuantileTransformer(
                                     output_distribution="normal", random_state=42),
                                     LogisticRegression(max_iter=2000))),
    ("random forest (100)",      RandomForestClassifier(n_estimators=100,
                                     random_state=42, n_jobs=-1)),
]
a10_rows = []
print(f"  {'classifier':<28}{'acc':>9}{'f1':>9}")
for _tag, _clf in a10_ladder:
    if _clf is None:
        _p = np.full_like(y_t_test, int(np.bincount(y_t_train).argmax()))
    else:
        _clf.fit(X_t_train, y_t_train); _p = _clf.predict(X_t_test)
    _a = float(accuracy_score(y_t_test, _p))
    a10_rows.append({"classifier": _tag, "acc": _a,
                     "f1": float(f1_score(y_t_test, _p, zero_division=0))})
    print(f"  {_tag:<28}{_a:>9.4f}{a10_rows[-1]['f1']:>9.4f}")
a10_ceiling_full = a10_rows[-1]["acc"]

# A10.3 Multiplicity, identical protocol to A9b
print("\n" + "-" * 78)
print("A10.3  Solution multiplicity (full feature space)")
print("-" * 78)
_wp = {s: RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1
        ).fit(X_t_train, y_t_train).predict(X_t_test) for s in [0, 1, 2, 3, 4]}
a10_within = float(np.median([1.0 - float((_wp[a] == _wp[b]).mean())
                              for a, b in itertools.combinations(sorted(_wp), 2)]))
print(f"  within-family disagreement (5 forests): median={a10_within:.5f}")

_fam = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1),
    "ExtraTrees":   ExtraTreesClassifier(n_estimators=100, random_state=0, n_jobs=-1),
    "HistGB":       HistGradientBoostingClassifier(random_state=0),
    "MLP":          make_pipeline(QuantileTransformer(output_distribution="normal",
                                                      random_state=0),
                                  MLPClassifier(hidden_layer_sizes=(128, 64),
                                                max_iter=1500, random_state=0)),
    "kNN(k=5)":     make_pipeline(QuantileTransformer(output_distribution="normal",
                                                      random_state=0),
                                  KNeighborsClassifier(n_neighbors=5)),
    "SVM(rbf)":     make_pipeline(QuantileTransformer(output_distribution="normal",
                                                      random_state=0),
                                  SVC(C=1.0, kernel="rbf")),
}
_fp, _fa = {}, {}
for _n, _c in _fam.items():
    _c.fit(X_t_train, y_t_train); _p = _c.predict(X_t_test)
    _fp[_n], _fa[_n] = _p, float(accuracy_score(y_t_test, _p))
_best = max(_fa.values())
_qual = [n for n, a in _fa.items() if a >= _best - 0.02]
print(f"\n  across-family (ceiling {_best:.4f}, tolerance 0.02)")
for _n, _a in sorted(_fa.items(), key=lambda kv: -kv[1]):
    print(f"    {_n:<14} {_a:.4f}   {'qualifies' if _n in _qual else 'EXCLUDED'}")
a10_across = float(np.median([1.0 - float((_fp[a] == _fp[b]).mean())
                              for a, b in itertools.combinations(sorted(_qual), 2)]))
print(f"    disagreement among qualified: median={a10_across:.5f} "
      f"({len(_qual)} families)")

# A10.4 Verdict against the pre-registered prediction
print("\n" + "=" * 78)
print("A10.4  CONFIRMATORY TEST — classical half")
print("=" * 78)
_pf = "/kaggle/working/a9b_prediction.json"
if not os.path.exists(_pf):
    print(f"  {_pf} not found — run A9b before this cell so the prediction")
    print("  is on record with a timestamp preceding this measurement.")
else:
    _pred = json.load(open(_pf))
    _e, _h = _pred["easy"], _pred["hard"]
    _lo, _hi = sorted([_e["within"], _h["within"]])
    _clo, _chi = sorted([_e["ceiling"], _h["ceiling"]])
    print(f"\n  recorded: {_e['dataset']} ceiling {_e['ceiling']:.4f} -> "
          f"within {_e['within']:.5f}")
    print(f"            {_h['dataset']} ceiling {_h['ceiling']:.4f} -> "
          f"within {_h['within']:.5f}")
    print(f"\n  measured: {T_NAME} ceiling {a10_ceiling_full:.4f} -> "
          f"within {a10_within:.5f}")

    _in_ceiling = _clo <= a10_ceiling_full <= _chi
    _in_within  = _lo <= a10_within <= _hi
    if not _in_ceiling:
        print(f"\n  The ceiling falls OUTSIDE the bracket [{_clo:.4f}, {_chi:.4f}].")
        print("  The interpolation prediction is not applicable to this corpus;")
        print("  it is neither confirmed nor falsified. Report the measurement,")
        print("  state that the confirmatory test remains outstanding, and say")
        print("  which direction the extrapolation would imply.")
        _verdict = "not applicable (ceiling outside bracket)"
    elif _in_within:
        print(f"\n  Within-family disagreement lies inside [{_lo:.5f}, {_hi:.5f}]")
        print("  and the ordering by ceiling is reproduced. The classical half of")
        print("  the prediction is CONFIRMED on a corpus not used to form it.")
        _verdict = "confirmed (classical half)"
    else:
        print(f"\n  Within-family disagreement lies OUTSIDE [{_lo:.5f}, {_hi:.5f}].")
        print("  The prediction is FALSIFIED. Report it as such: the relationship")
        print("  between task difficulty and solution multiplicity does not hold")
        print("  in the form stated, and the interpretation offered for the")
        print("  language-model result must be withdrawn.")
        _verdict = "falsified"
    print(f"\n  verdict: {_verdict}")

a10_summary = {"corpus": T_NAME, "benign_labels": sorted(t_benign_set),
               "removed_identifier_columns": _id_cols,
               "single_feature_separators": [{"feature": c, "acc": v}
                                             for c, v in _leaky],
               "n_features": len(feature_names_t),
               "n_test": int(len(y_t_test)), "ceiling_full": a10_ceiling_full,
               "within_disagreement": a10_within,
               "across_disagreement": a10_across,
               "qualified_families": _qual,
               "dropped_categorical": _dropped,
               "ladder": a10_rows,
               "verdict_classical_half": (_verdict if os.path.exists(_pf) else "prediction file missing")}
pd.DataFrame(a10_rows).to_csv(f"/kaggle/working/a10_ladder_{T_NAME}.csv", index=False)
with open(f"/kaggle/working/a10_summary_{T_NAME}.json", "w") as _f:
    json.dump(a10_summary, _f, indent=2)
print(f"\n  Saved -> a10_ladder_{T_NAME}.csv, a10_summary_{T_NAME}.json")
print(f"  Next: fine-tune adapters on this corpus (A11), then measure the")
print(f"        language-model half of the prediction (A12).")
print(f"A10 completed in {(time.time() - a10_t0)/60:.1f} min")
