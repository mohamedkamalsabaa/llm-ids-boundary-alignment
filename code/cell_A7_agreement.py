# Functional equivalence between the surrogate and the targets
import numpy as np, pandas as pd, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score

print("=" * 78)
print("A7 — FUNCTIONAL EQUIVALENCE: SURROGATE vs LANGUAGE MODEL")
print("=" * 78)

a7_t0 = time.time()
a7_Xtr, a7_ytr = np.asarray(X_train, dtype=np.float32), np.asarray(y_train)
a7_Xte, a7_yte = np.asarray(X_test,  dtype=np.float32), np.asarray(y_test)
a7_mode = globals().get("EX_SCALE_MODE", "prop")
a7_EPS  = globals().get("e1_EPSILONS", [0.01, 0.05, 0.10])[0]
# The context windows come from Cell B when it has run, otherwise from A5, so this cell
_a7_src = (e1_visibility if "e1_visibility" in globals()
           else a5_vis if "a5_vis" in globals() else None)
assert _a7_src is not None, \
    "run Cell A5 (or Cell B) first so the per-model context windows are known"
a7_win  = {m: int(r["visible_min"]) for m, r in _a7_src.items()}
print(f"\n  windows: {a7_win}   eps={a7_EPS}   scale={a7_mode}")

a7_rows = []
for _name, _info in llm_results.items():
    _k = a7_win[_name]
    print("\n" + "-" * 78)
    print(f"{_name}  vs  random forest on features[0:{_k}]")
    print("-" * 78)

    _rf = RandomForestClassifier(n_estimators=100, random_state=42,
                                 n_jobs=-1).fit(a7_Xtr[:, :_k], a7_ytr)
    _Xk = a7_Xte[:, :_k]
    _sc, _ = ex_feature_scales(_Xk, mode=a7_mode)
    _mk = np.ones(_k, dtype=bool)

    _sw = ex_probe_report(_Xk, _rf, _mk, _sc,
                          rel_deltas=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
                          n_sample=200, seed=0)
    _ok = [p for p in _sw if p["density_masked"] >= 0.05]
    _d  = float(_ok[0]["rel_delta"]) if _ok else float(_sw[-1]["rel_delta"])
    _g  = ex_rf_grad_sign_scaled(_Xk, _rf, _mk, _sc, _d)
    _Xk_adv = ex_fgsm_scaled(_Xk, _g, a7_EPS, _mk, _Xk.min(0), _Xk.max(0), _sc)
    _X_adv  = a7_Xte.copy(); _X_adv[:, :_k] = _Xk_adv

    _s_clean = _rf.predict(_Xk)
    _s_adv   = _rf.predict(_Xk_adv)

    _model, _tok = ex_load_llm(_info, "nf4")
    _m_clean = ex_predict(_model, _tok, a7_Xte, rows_to_prompts)
    _m_adv   = ex_predict(_model, _tok, _X_adv, rows_to_prompts)
    del _model, _tok; ex_gc()

    def _agree(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float((a == b).mean()), float(cohen_kappa_score(a, b))

    _ac, _kc = _agree(_s_clean, _m_clean)
    _aa, _ka = _agree(_s_adv,   _m_adv)

    _sf = _s_clean != _s_adv  # Samples the surrogate flips
    _mf = _m_clean != _m_adv  # Samples the model flips
    _inter = int(np.logical_and(_sf, _mf).sum())
    _union = int(np.logical_or(_sf, _mf).sum())
    _jac   = _inter / _union if _union else float("nan")
    _frac  = _inter / _sf.sum() if _sf.sum() else float("nan")

    print(f"  accuracy      surrogate={accuracy_score(a7_yte, _s_clean):.4f}   "
          f"model={accuracy_score(a7_yte, _m_clean):.4f}")
    print(f"  agreement     clean={_ac:.4f} (kappa {_kc:.4f})   "
          f"adversarial={_aa:.4f} (kappa {_ka:.4f})")
    print(f"  flips         surrogate={int(_sf.sum())}   model={int(_mf.sum())}   "
          f"shared={_inter}")
    print(f"  Jaccard(flips)={_jac:.4f}   model reproduces "
          f"{_frac*100:.1f}% of the surrogate's flips")

    a7_rows.append({"model": _name, "window": _k,
                    "surrogate_acc": float(accuracy_score(a7_yte, _s_clean)),
                    "model_acc": float(accuracy_score(a7_yte, _m_clean)),
                    "agreement_clean": _ac, "kappa_clean": _kc,
                    "agreement_adv": _aa, "kappa_adv": _ka,
                    "flips_surrogate": int(_sf.sum()), "flips_model": int(_mf.sum()),
                    "flips_shared": _inter, "jaccard_flips": _jac,
                    "frac_of_surrogate_flips": _frac})

a7_df = pd.DataFrame(a7_rows)
a7_df.to_csv("/kaggle/working/a7_functional_equivalence.csv", index=False)

print("\n" + "=" * 78)
print("A7 VERDICT")
print("=" * 78)
for _, _r in a7_df.iterrows():
    if _r["agreement_clean"] >= 0.99 and _r["jaccard_flips"] >= 0.90:
        _v = ("high agreement and failure-set overlap on evaluated samples")
    elif _r["agreement_clean"] >= 0.99:
        _v = ("high clean agreement, different evaluated failure sets")
    elif _r["agreement_clean"] >= 0.95:
        _v = "close but distinguishable"
    else:
        _v = "materially different decision functions"
    print(f"  {_r['model']:<16} agreement={_r['agreement_clean']:.4f}  "
          f"kappa={_r['kappa_clean']:.4f}  Jaccard={_r['jaccard_flips']:.4f}  -> {_v}")

print("\n  For the manuscript:")
print("  * Report agreement alongside accuracy. Two systems that reach the same")
print("    accuracy on the same inputs are not thereby shown to be equivalent;")
print("    the sample-level statistics above are what settle it.")
print("  * Kappa is reported because the split is balanced and both systems are")
print("    accurate, so raw agreement is high by construction.")
with open("/kaggle/working/a7_functional_equivalence.json", "w") as _f:
    json.dump({"windows": a7_win, "eps": a7_EPS, "scale_mode": a7_mode,
               "rows": a7_rows}, _f, indent=2)
print(f"\n  Saved -> a7_functional_equivalence.csv / .json")
print(f"A7 completed in {(time.time() - a7_t0)/60:.1f} min")
