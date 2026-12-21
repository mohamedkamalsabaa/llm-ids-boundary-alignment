# Which features carry the vulnerability?
import numpy as np, pandas as pd, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer

print("=" * 78)
print("A24 — FEATURE-LEVEL ATTRIBUTION OF THE VULNERABILITY  [exploratory]")
print("=" * 78)
a24_t0 = time.time()

A24_EPS = globals().get("A13_EPS", 0.01)
A24_REL = globals().get("e1_REL_DELTA", 1e-5)
# The window is measured here rather than imported.
from transformers import AutoTokenizer
a24_vis = {}
for _n, _info in llm_results.items():
    _tok = AutoTokenizer.from_pretrained(_info["tok_path"], trust_remote_code=True)
    if _tok.pad_token is None: _tok.pad_token = _tok.eos_token
    a24_vis[_n] = ex_visibility_report(_tok, to_prompt,
                                       np.asarray(X_test, np.float32),
                                       feature_names, N_FEAT,
                                       n_probe=globals().get("EX_PROBE_N", 64))
    print(f"  {_n:<16} reads {a24_vis[_n]['visible_min']}/"
          f"{a24_vis[_n]['visible_median']:.0f}/{a24_vis[_n]['visible_max']} "
          f"features (min/median/max over a 64-row probe)")
    del _tok; ex_gc()
A24_K = int(max(r["visible_max"] for r in a24_vis.values()))
A24_SHARED = int(min(r["visible_min"] for r in a24_vis.values()))
print(f"\n  sweeping features 0..{A24_K-1} (union window); "
      f"features 0..{A24_SHARED-1} are read by every model")

a24_X, a24_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a24_scales_prop, _ = ex_feature_scales(a24_X, mode="prop")
a24_scales_abs = np.ones_like(a24_scales_prop, dtype=np.float32)
a24_full = np.ones(a24_X.shape[1], dtype=bool)
a24_lo, a24_hi = a24_X.min(0), a24_X.max(0)

# One surrogate is used throughout.
a24_sur_win = RandomForestClassifier(n_estimators=100, random_state=42,
                                     n_jobs=-1).fit(X_train[:, :A24_K], y_train)
a24_clean_win = a24_sur_win.predict(a24_X[:, :A24_K])
print(f"  window surrogate ({A24_K} features): acc="
      f"{accuracy_score(a24_y, a24_clean_win):.4f}")

# M1 Gradient support per feature, per budget definition
print("\n" + "-" * 78)
print("M1  Where the surrogate gradient is non-zero")
print("-" * 78)
a24_grad_prop = ex_rf_grad_sign_scaled(a24_X[:, :A24_K], a24_sur_win,
                                       np.ones(A24_K, bool),
                                       a24_scales_prop[:, :A24_K], A24_REL)
a24_grad_abs  = ex_rf_grad_sign_scaled(a24_X[:, :A24_K], a24_sur_win,
                                       np.ones(A24_K, bool),
                                       a24_scales_abs[:, :A24_K], 1e-3)
_dens_prop = (a24_grad_prop != 0).mean(0)
_dens_abs  = (a24_grad_abs  != 0).mean(0)
print(f"  {'feat':>5} {'name':<34}{'prop':>8}{'abs':>8}")
for _j in range(A24_K):
    _mark = "*" if _j >= A24_SHARED else " "
    print(f"  {_j:>5}{_mark}{str(feature_names[_j])[:33]:<34}"
          f"{_dens_prop[_j]:>8.3f}{_dens_abs[_j]:>8.3f}")
print(f"  mean over the window: proportional {_dens_prop[:A24_K].mean():.3f}, "
      f"absolute {_dens_abs[:A24_K].mean():.3f}")
print("  (* marks features outside the shared window)")

# M2 What the study's adversarial set actually moves
_rel_move = np.zeros(A24_K)
_X_adv_win = ex_fgsm_scaled(a24_X[:, :A24_K], a24_grad_prop, A24_EPS,
                            np.ones(A24_K, bool), a24_lo[:A24_K],
                            a24_hi[:A24_K], a24_scales_prop[:, :A24_K])
for _j in range(A24_K):
    _d = np.abs(_X_adv_win[:, _j].astype(np.float64) -
                a24_X[:, _j].astype(np.float64))
    _rel_move[_j] = float(np.median(_d / np.maximum(a24_scales_prop[:, _j], 1e-30)))

# M3/M4 Necessity and sufficiency, on the surrogate window
print("\n" + "-" * 78)
print("M3/M4  Leave-one-out and single-feature attacks")
print("-" * 78)
# The claim this cell exists to support is about the language models, so the per-feature
A24_EVALUATE_ADAPTERS = globals().get("a24_adapters", None) is not None
if not A24_EVALUATE_ADAPTERS:
    print("\n  [note] no adapters supplied in `a24_adapters`; the sweep will")
    print("  report surrogate evasion only, which supports a claim about the")
    print("  surrogate and not about the language models. To measure the")
    print("  models, set a24_adapters = {'robust': (model, tok), "
          "'vulnerable': (model, tok)} before running this cell — cell A21")
    print("  leaves exactly that pair in `a21_models`.")

def _win_attack(mask_cols):
    """Adversarial set in which only mask_cols may move, embedded back into the full feature vector"""
    _m = np.zeros(A24_K, dtype=bool); _m[list(mask_cols)] = True
    _g = ex_rf_grad_sign_scaled(a24_X[:, :A24_K], a24_sur_win, _m,
                                a24_scales_prop[:, :A24_K], A24_REL)
    _Xw = ex_fgsm_scaled(a24_X[:, :A24_K], _g, A24_EPS, _m,
                         a24_lo[:A24_K], a24_hi[:A24_K],
                         a24_scales_prop[:, :A24_K])
    _Xfull = a24_X.copy(); _Xfull[:, :A24_K] = _Xw
    _sev = ex_asr_by_class(a24_y, a24_clean_win,
                           a24_sur_win.predict(_Xw))["evasion_asr"]
    return _Xfull, _sev

def _win_evasion(mask_cols):
    """Surrogate evasion and, when adapters are supplied, model evasion."""
    _Xfull, _sev = _win_attack(mask_cols)
    out = {"surrogate": _sev}
    if A24_EVALUATE_ADAPTERS:
        for _tag, (_m_, _tk_) in a24_adapters.items():
            _pc = a24_clean_pred[_tag]
            _pa = ex_predict(_m_, _tk_, _Xfull, rows_to_prompts)
            out[_tag] = ex_asr_by_class(a24_y, _pc, _pa)["evasion_asr"]
    return out

a24_clean_pred = {}
if A24_EVALUATE_ADAPTERS:
    for _tag, (_m_, _tk_) in a24_adapters.items():
        a24_clean_pred[_tag] = ex_predict(_m_, _tk_, a24_X, rows_to_prompts)
        print(f"  {_tag:<11} clean acc = "
              f"{accuracy_score(a24_y, a24_clean_pred[_tag]):.4f}")

_all_cols = list(range(A24_K))
_base = _win_evasion(_all_cols)
_base_ev = _base["surrogate"]
print(f"  all {A24_K} features: " +
      "  ".join(f"{k} {v:.4f}" for k, v in _base.items()))
a24_rows = []
for _j in range(A24_K):
    _loo = _win_evasion([c for c in _all_cols if c != _j])
    _one = _win_evasion([_j])
    _row = {"feature": _j, "name": str(feature_names[_j]),
            "in_shared_window": bool(_j < A24_SHARED),
            "grad_density_prop": float(_dens_prop[_j]),
            "grad_density_abs": float(_dens_abs[_j]),
            "median_relative_move": float(_rel_move[_j]),
            "evasion_leave_one_out": _loo["surrogate"],
            "necessity": _base_ev - _loo["surrogate"],
            "evasion_single": _one["surrogate"],
            "sufficiency": _one["surrogate"]}
    for _tag in (k for k in _one if k != "surrogate"):
        _row[f"single_{_tag}"] = _one[_tag]
        _row[f"loo_{_tag}"] = _loo[_tag]
        _row[f"necessity_{_tag}"] = _base[_tag] - _loo[_tag]
    a24_rows.append(_row)
    _extra = "".join(f" | {t} alone {_one[t]:.4f}"
                     for t in _one if t != "surrogate")
    print(f"  {_j:>3} {str(feature_names[_j])[:26]:<28}"
          f" LOO {_loo['surrogate']:.4f} | alone {_one['surrogate']:.4f}{_extra}")

a24_df = pd.DataFrame(a24_rows)
a24_df.to_csv("/kaggle/working/a24_feature_attribution.csv", index=False)

# A24.5 Reading
print("\n" + "=" * 78)
print("A24 READING  [exploratory: features ranked after the fact]")
print("=" * 78)
_suff = a24_df.sort_values("sufficiency", ascending=False)
_nec  = a24_df.sort_values("necessity", ascending=False)
print(f"\n  most sufficient (attack alone):")
for _, _r in _suff.head(3).iterrows():
    print(f"    feature {int(_r.feature)} {_r['name'][:34]:<36} {_r.sufficiency:.4f}"
          f"{'  [outside shared window]' if not _r.in_shared_window else ''}")
print(f"  most necessary (removing it costs most):")
for _, _r in _nec.head(3).iterrows():
    print(f"    feature {int(_r.feature)} {_r['name'][:34]:<36} {_r.necessity:+.4f}"
          f"{'  [outside shared window]' if not _r.in_shared_window else ''}")

_top_suff = float(_suff.sufficiency.iloc[0])
_concentrated = _top_suff >= 0.5 * _base_ev
if A24_EVALUATE_ADAPTERS and "single_vulnerable" in a24_df.columns:
    _mv = a24_df.sort_values("single_vulnerable", ascending=False)
    print("\n  most sufficient FOR THE VULNERABLE ADAPTER (the claim that matters):")
    for _, _r in _mv.head(3).iterrows():
        _rob = _r.get("single_robust", float("nan"))
        print(f"    feature {int(_r.feature)} {_r['name'][:30]:<32} "
              f"vulnerable {_r.single_vulnerable:.4f} | robust {_rob:.4f}"
              f"{'  [outside shared window]' if not _r.in_shared_window else ''}")
    print("  A feature that moves the vulnerable adapter and not the robust one")
    print("  is where the two differ; a feature that moves neither cannot")
    print("  explain the difference however important it is to the surrogate.")
else:
    print("\n  [scope] adapters were not supplied, so the ranking above")
    print("  describes the surrogate. It identifies candidate features; it")
    print("  does not show that they explain either model's behaviour.")

if _concentrated:
    print(f"\n  A single feature alone reaches {_top_suff:.4f} of the "
          f"{_base_ev:.4f} attainable with all {A24_K}.")
    print("  The vulnerability is concentrated rather than distributed, which")
    print("  links the two determinants: the budget decides whether that")
    print("  feature can move, and the window decides whether the model reads")
    print("  it. State it as a hypothesis and confirm it on a fresh split")
    print("  before presenting it as the mechanism.")
else:
    print(f"\n  No single feature reaches half of the joint evasion "
          f"({_top_suff:.4f} against {_base_ev:.4f}), and leave-one-out costs")
    print("  are small, so the attack acts through a set of features rather")
    print("  than through one. The determinants remain separate observations.")

_outside = a24_df[~a24_df.in_shared_window]
if len(_outside):
    print(f"\n  Features {list(_outside.feature)} lie outside the shared window:")
    print(f"    alone they reach {_outside.sufficiency.max():.4f} evasion, and")
    print(f"    their mean gradient density is "
          f"{_outside.grad_density_prop.mean():.3f} under the proportional")
    print(f"    budget against {_outside.grad_density_abs.mean():.3f} under the")
    print("    absolute one. These are the features a wider window admits.")


with open("/kaggle/working/a24_feature_attribution.json", "w") as _f:
    json.dump({"window": A24_K, "shared": A24_SHARED,
               "joint_evasion": _base_ev, "concentrated": bool(_concentrated),
               "status": "exploratory", "rows": a24_rows}, _f, indent=2,
              default=float)
print(f"\n  Saved -> a24_feature_attribution.csv / .json")
print(f"A24 completed in {(time.time() - a24_t0)/60:.1f} min")
