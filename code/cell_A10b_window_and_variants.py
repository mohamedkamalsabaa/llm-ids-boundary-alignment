# Corrected comparison, and corpus variants
import numpy as np, pandas as pd, json, os, time, itertools
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer

print("=" * 78)
print("A10b — VISIBLE WINDOW AND CORPUS VARIANTS")
print("=" * 78)
a10b_t0 = time.time()

# A10b.1 Measure the visible window, then redo the comparison there
print("\n" + "-" * 78)
print("A10b.1  Effective context on this corpus")
print("-" * 78)
a10b_vis = {}
for _n, _i in llm_results.items():
    _t = AutoTokenizer.from_pretrained(_i["tok_path"], trust_remote_code=True)
    if _t.pad_token is None:
        _t.pad_token = _t.eos_token
    a10b_vis[_n] = ex_visibility_report(_t, to_prompt_t, X_t_test,
                                        feature_names_t, N_FEAT_T, n_probe=64)
    print(f"  {_n:<16} visible: min={a10b_vis[_n]['visible_min']:>3} "
          f"median={a10b_vis[_n]['visible_median']:>5.1f} "
          f"max={a10b_vis[_n]['visible_max']:>3}")
    del _t; ex_gc()
a10b_k = int(min(r["visible_min"] for r in a10b_vis.values()))
print(f"\n  shared visible window: features[0:{a10b_k}]  "
      f"({a10b_k}/{len(feature_names_t)} = "
      f"{100*a10b_k/len(feature_names_t):.1f}%)")
print(f"  first {a10b_k} features: {feature_names_t[:a10b_k]}")


def a10b_measure(Xtr, ytr, Xte, yte, k, seeds=(0, 1, 2, 3, 4)):
    """Ceiling, difficulty ladder and reinitialization spread on features[0:k]."""
    Xtr_k, Xte_k = Xtr[:, :k], Xte[:, :k]
    _p = {s: RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1
           ).fit(Xtr_k, ytr).predict(Xte_k) for s in seeds}
    _within = float(np.median([1.0 - float((_p[a] == _p[b]).mean())
                               for a, b in itertools.combinations(sorted(_p), 2)]))
    _ceiling = float(accuracy_score(yte, _p[0]))
    _stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xtr_k, ytr)
    _d3    = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr_k, ytr)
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
    }
    _fp, _fa = {}, {}
    for _n, _c in _fam.items():
        _c.fit(Xtr_k, ytr); _q = _c.predict(Xte_k)
        _fp[_n], _fa[_n] = _q, float(accuracy_score(yte, _q))
    _best = max(_fa.values())
    _qual = [n for n, a in _fa.items() if a >= _best - 0.02]
    _across = float(np.median([1.0 - float((_fp[a] == _fp[b]).mean())
                               for a, b in itertools.combinations(sorted(_qual), 2)])) \
              if len(_qual) > 1 else float("nan")
    return {"ceiling": _ceiling, "within": _within, "across": _across,
            "stump": float(accuracy_score(yte, _stump.predict(Xte_k))),
            "depth3": float(accuracy_score(yte, _d3.predict(Xte_k))),
            "n_qualified": len(_qual)}


a10b_full = a10b_measure(X_t_train, y_t_train, X_t_test, y_t_test,
                         len(feature_names_t))
a10b_win  = a10b_measure(X_t_train, y_t_train, X_t_test, y_t_test, a10b_k)
print(f"\n  {'space':<22}{'ceiling':>10}{'stump':>9}{'depth3':>9}"
      f"{'within':>10}{'across':>10}")
print(f"  {'full (' + str(len(feature_names_t)) + ')':<22}"
      f"{a10b_full['ceiling']:>10.4f}{a10b_full['stump']:>9.4f}"
      f"{a10b_full['depth3']:>9.4f}{a10b_full['within']:>10.5f}"
      f"{a10b_full['across']:>10.5f}")
print(f"  {'visible (' + str(a10b_k) + ')':<22}"
      f"{a10b_win['ceiling']:>10.4f}{a10b_win['stump']:>9.4f}"
      f"{a10b_win['depth3']:>9.4f}{a10b_win['within']:>10.5f}"
      f"{a10b_win['across']:>10.5f}")

_pf = "/kaggle/working/a9b_prediction.json"
if os.path.exists(_pf):
    _pred = json.load(open(_pf))
    _lo, _hi = sorted([_pred["easy"]["within"], _pred["hard"]["within"]])
    _clo, _chi = sorted([_pred["easy"]["ceiling"], _pred["hard"]["ceiling"]])
    print(f"\n  Comparison on the same footing as the recorded prediction")
    print(f"  (window-restricted, as A9b measured it):")
    print(f"    recorded interval: ceiling [{_clo:.4f}, {_chi:.4f}]  "
          f"within [{_lo:.5f}, {_hi:.5f}]")
    print(f"    measured here    : ceiling {a10b_win['ceiling']:.4f}  "
          f"within {a10b_win['within']:.5f}")
    _mid_c = _clo < a10b_win["ceiling"] < _chi
    _mid_w = _lo < a10b_win["within"] < _hi
    _near_edge = abs(a10b_win["within"] - _lo) < 1e-9 or \
                 abs(a10b_win["within"] - _hi) < 1e-9
    if not _mid_c:
        print("\n    The ceiling is outside the recorded bracket, so this corpus")
        print("    cannot serve as the interpolation test. Reported as a")
        print("    measurement, not as evidence for or against the hypothesis.")
    elif _near_edge:
        print("\n    The spread sits at the boundary of the recorded interval")
        print("    rather than inside it. A hypothesis of this form predicts the")
        print("    extreme value at the extreme ceiling, so agreement here")
        print("    discriminates weakly. Treated as consistent but uninformative.")
    elif _mid_w:
        print("\n    Both quantities lie strictly inside the recorded interval.")
    else:
        print("\n    The spread lies outside the recorded interval: falsified on")
        print("    the footing the prediction was stated.")


with open("/kaggle/working/a10b_summary.json", "w") as f:
    json.dump({"visible_window": a10b_k, "per_model_visibility": a10b_vis, "full_space": a10b_full, "visible_space": a10b_win}, f, indent=2)
