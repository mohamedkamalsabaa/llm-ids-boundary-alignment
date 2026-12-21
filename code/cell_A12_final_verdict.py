# Language-model half of the confirmatory test, and the assembled three-corpus table
import numpy as np, pandas as pd, json, os, time, itertools
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score

print("=" * 78)
print("A12 — CONFIRMATORY TEST: LANGUAGE-MODEL HALF")
print("=" * 78)

a12_t0 = time.time()
a12_name = globals().get("T_NAME", "third corpus")
a12_mode = globals().get("EX_SCALE_MODE", "prop")
a12_eps  = globals().get("e1_EPSILONS", [0.01, 0.05, 0.10])[0]
a12_win  = {m: int(r["visible_min"]) for m, r in a10b_vis.items()}
print(f"\n  corpus={a12_name}   windows={a12_win}   eps={a12_eps}")

# A12.1 Per-model equivalence, identical protocol to A7 / A7c
a12_rows = []
for _name, _info in llm_results_t.items():
    _k = a12_win[_name]
    print("\n" + "-" * 78)
    print(f"{_name}  vs  random forest on features[0:{_k}]")
    print("-" * 78)

    _rf = RandomForestClassifier(n_estimators=100, random_state=42,
                                 n_jobs=-1).fit(X_t_train[:, :_k], y_t_train)
    _Xk = X_t_test[:, :_k]
    _sc, _ = ex_feature_scales(_Xk, mode=a12_mode)
    _mk = np.ones(_k, dtype=bool)

    _sw = ex_probe_report(_Xk, _rf, _mk, _sc,
                          rel_deltas=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
                          n_sample=200, seed=0)
    _ok = [p for p in _sw if p["density_masked"] >= 0.05]
    _d  = float(_ok[0]["rel_delta"]) if _ok else float(_sw[-1]["rel_delta"])
    _g  = ex_rf_grad_sign_scaled(_Xk, _rf, _mk, _sc, _d)
    _Xk_adv = ex_fgsm_scaled(_Xk, _g, a12_eps, _mk, _Xk.min(0), _Xk.max(0), _sc)
    _X_adv  = X_t_test.copy(); _X_adv[:, :_k] = _Xk_adv

    _s_clean, _s_adv = _rf.predict(_Xk), _rf.predict(_Xk_adv)
    _model, _tok = ex_load_llm(_info, "nf4")
    _m_clean = ex_predict(_model, _tok, X_t_test, rows_to_prompts_t)
    _m_adv   = ex_predict(_model, _tok, _X_adv,   rows_to_prompts_t)
    del _model, _tok; ex_gc()

    _ac = float((_s_clean == _m_clean).mean())
    _kc = float(cohen_kappa_score(_s_clean, _m_clean))
    _aa = float((_s_adv == _m_adv).mean())
    _sf, _mf = _s_clean != _s_adv, _m_clean != _m_adv
    _inter = int(np.logical_and(_sf, _mf).sum())
    _union = int(np.logical_or(_sf, _mf).sum())
    _jac   = _inter / _union if _union else float("nan")

    print(f"  accuracy      surrogate={accuracy_score(y_t_test, _s_clean):.4f}   "
          f"model={accuracy_score(y_t_test, _m_clean):.4f}")
    print(f"  agreement     clean={_ac:.4f} (kappa {_kc:.4f})   adversarial={_aa:.4f}")
    print(f"  flips         surrogate={int(_sf.sum())}  model={int(_mf.sum())}  "
          f"shared={_inter}")
    print(f"  Jaccard(failures)={_jac:.4f}")

    a12_rows.append({"dataset": a12_name, "model": _name, "window": _k,
                     "surrogate_acc": float(accuracy_score(y_t_test, _s_clean)),
                     "model_acc": float(accuracy_score(y_t_test, _m_clean)),
                     "agreement_clean": _ac, "kappa_clean": _kc,
                     "agreement_adv": _aa,
                     "flips_surrogate": int(_sf.sum()), "flips_model": int(_mf.sum()),
                     "flips_shared": _inter, "jaccard_flips": _jac})

a12_df = pd.DataFrame(a12_rows)
a12_df.to_csv(f"/kaggle/working/a12_equivalence_{a12_name}.csv", index=False)

# A12.2 Three-corpus table
print("\n" + "=" * 78)
print("A12.2  ASSEMBLED RESULT — three corpora, identical protocol")
print("=" * 78)

def _load(path, tag, ceiling, within):
    if not os.path.exists(path):
        print(f"  [missing] {tag}: {os.path.basename(path)}")
        return None
    _d = pd.read_csv(path)
    _d["dataset"], _d["ceiling"], _d["within"] = tag, ceiling, within
    return _d

_parts = [
    _load("/kaggle/working/a7_functional_equivalence.csv", "N-BaIoT", 0.9960, 0.00050),
    _load("/kaggle/working/a7c_functional_equivalence_cic.csv", "CICIoT2023", 0.9035, 0.01875),
]
_third = a12_df.copy()
_third["ceiling"] = a10b_win["ceiling"]
_third["within"]  = a10b_win["within"]
_parts.append(_third)
a12_all = pd.concat([p for p in _parts if p is not None], ignore_index=True)
a12_all.to_csv("/kaggle/working/a12_three_corpus_table.csv", index=False)

print(f"\n  {'corpus':<13}{'ceiling':>9}{'within':>9}{'model':<17}"
      f"{'agreement':>11}{'kappa':>9}{'Jaccard':>10}")
print("  " + "-" * 76)
for _tag in ["N-BaIoT", a12_name, "CICIoT2023"]:
    _sub = a12_all[a12_all.dataset == _tag]
    if not len(_sub):
        continue
    for _, _r in _sub.iterrows():
        print(f"  {_tag:<13}{_r['ceiling']:>9.4f}{_r['within']:>9.5f}"
              f"{_r['model']:<17}{_r['agreement_clean']:>11.4f}"
              f"{_r['kappa_clean']:>9.4f}{_r['jaccard_flips']:>10.4f}")

# A12.3 Verdict on the language-model half
print("\n" + "=" * 78)
print("A12.3  VERDICT")
print("=" * 78)
_grp = a12_all.groupby("dataset").agg(
    ceiling=("ceiling", "first"), jac=("jaccard_flips", "median"),
    agr=("agreement_clean", "median")).sort_values("ceiling", ascending=False)
print(f"\n  {'corpus':<14}{'ceiling':>9}{'median Jaccard':>17}{'median agreement':>19}")
for _t, _r in _grp.iterrows():
    print(f"  {_t:<14}{_r['ceiling']:>9.4f}{_r['jac']:>17.4f}{_r['agr']:>19.4f}")

if len(_grp) == 3:
    _o = list(_grp.index)
    _j = list(_grp["jac"])
    _monotone = _j[0] >= _j[1] >= _j[2]
    _third_between = min(_j[0], _j[2]) < _j[1] < max(_j[0], _j[2])
    print(f"\n  ordering by ceiling: {_o}")
    print(f"  median Jaccard in that order: "
          f"{_j[0]:.4f} -> {_j[1]:.4f} -> {_j[2]:.4f}")
    if _monotone and _third_between:
        print("\n  Failure-set overlap decreases monotonically with task ceiling")
        print("  across three corpora, and the third — measured after the")
        print("  prediction was recorded — falls strictly between the other two.")
        print("  Both halves of the prediction are confirmed on data that did")
        print("  not inform it.")
        _v = "confirmed (both halves)"
    elif _third_between:
        print("\n  The third corpus lies between the other two but the ordering")
        print("  is not monotone. Report the values and the departure.")
        _v = "partially confirmed"
    else:
        print("\n  The third corpus does not fall between the other two. The")
        print("  language-model half of the prediction is not confirmed; report")
        print("  the measurement and withdraw the interpolation claim.")
        _v = "not confirmed"
    print(f"\n  verdict: {_v}")
else:
    _v = "incomplete (a corpus is missing)"
    print(f"\n  verdict: {_v}")

print("\n  Limitations to carry into the manuscript:")
print("  * Difficulty is not one-dimensional. Ordered by ceiling the third")
print("    corpus is intermediate; ordered by the gap between a single")
print(f"    threshold and the ceiling it is the easiest of the three "
      f"({a10b_win['ceiling'] - a10b_win['stump']:.4f} against 0.156 and 0.123).")
print("    The prediction was stated in terms of ceiling and tested in those")
print("    terms; a different operationalisation could order them differently.")
print("  * One adapter per model per corpus; repeated-run analyses are separate.")
print("  * Two architecture families below 1.5B parameters, one serialisation")
print("    format, one prompt template.")

with open("/kaggle/working/a12_verdict.json", "w") as _f:
    json.dump({"corpus": a12_name, "verdict": _v,
               "per_corpus": _grp.reset_index().to_dict("records"),
               "stump_gap_third": float(a10b_win["ceiling"] - a10b_win["stump"])},
              _f, indent=2)
print(f"\n  Saved -> a12_equivalence_{a12_name}.csv, a12_three_corpus_table.csv,")
print(f"           a12_verdict.json")
print(f"A12 completed in {(time.time() - a12_t0)/60:.1f} min")
