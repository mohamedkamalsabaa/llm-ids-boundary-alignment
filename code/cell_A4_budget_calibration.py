# Budget calibration on the surrogate
import numpy as np, pandas as pd, time
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A4 — BUDGET CALIBRATION ON THE SURROGATE (no language models loaded)")
print("=" * 78)

_a4_X      = np.asarray(X_test, dtype=np.float32)
_a4_y      = np.asarray(y_test)
_a4_Xmin   = _a4_X.min(0)
_a4_Xmax   = _a4_X.max(0)
_a4_nfeat  = _a4_X.shape[1]
_a4_mode   = globals().get("EX_SCALE_MODE", "prop")
_a4_delta  = globals().get("e1_REL_DELTA", 1e-5)
_a4_scales, _ = ex_feature_scales(_a4_X, mode=_a4_mode)

# The partition must match the one E1 will use, or the calibration would not transfer.
_a4_vis = {}
for _n, _i in llm_results.items():
    _t = AutoTokenizer.from_pretrained(_i["tok_path"], trust_remote_code=True)
    if _t.pad_token is None:
        _t.pad_token = _t.eos_token
    _a4_vis[_n] = ex_visibility_report(_t, to_prompt, _a4_X, feature_names, N_FEAT,
                                       n_probe=32)
    del _t; ex_gc()
_a4_nmin = int(min(r["visible_min"] for r in _a4_vis.values()))
_a4_nmax = int(max(r["visible_max"] for r in _a4_vis.values()))
_a4_masks = ex_build_masks(_a4_nfeat, _a4_nmin, _a4_nmax)
print(f"\n  scale mode={_a4_mode}  probe step={_a4_delta:.0e}")
print(f"  VIS=[0:{_a4_nmin}] ({_a4_nmin} features)   "
      f"HID=[{_a4_nmax}:{_a4_nfeat}] ({_a4_nfeat - _a4_nmax} features)")

_a4_grid = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
_a4_clean_pred = rf_model.predict(_a4_X)
_a4_clean_acc  = float(accuracy_score(_a4_y, _a4_clean_pred))
print(f"  surrogate clean accuracy = {_a4_clean_acc:.4f}")

_a4_grad = {v: ex_rf_grad_sign_scaled(_a4_X, rf_model, _a4_masks[v],
                                      _a4_scales, _a4_delta)
            for v in ("ALL", "VIS")}
for _v, _g in _a4_grad.items():
    _m = _a4_masks[_v]
    print(f"  gradient density on {_v}: {(_g[:, _m] != 0).mean():.3f}")

print(f"\n  {'eps':>6}{'ALL acc':>10}{'ALL delta':>11}{'ALL evade':>11}"
      f"{'VIS acc':>10}{'VIS delta':>11}{'VIS evade':>11}")
print("  " + "-" * 70)

_a4_rows = []
for _eps in _a4_grid:
    _rec = {"eps": _eps}
    for _v in ("ALL", "VIS"):
        _Xa = ex_fgsm_scaled(_a4_X, _a4_grad[_v], _eps, _a4_masks[_v],
                             _a4_Xmin, _a4_Xmax, _a4_scales)
        _p   = rf_model.predict(_Xa)
        _acc = float(accuracy_score(_a4_y, _p))
        _cls = ex_asr_by_class(_a4_y, _a4_clean_pred, _p)
        _rec[f"{_v}_acc"]     = _acc
        _rec[f"{_v}_delta"]   = _acc - _a4_clean_acc
        _rec[f"{_v}_evasion"] = _cls["evasion_asr"]
    _a4_rows.append(_rec)
    print(f"  {_eps:>6.2f}{_rec['ALL_acc']:>10.4f}{_rec['ALL_delta']:>+11.4f}"
          f"{_rec['ALL_evasion']:>11.4f}{_rec['VIS_acc']:>10.4f}"
          f"{_rec['VIS_delta']:>+11.4f}{_rec['VIS_evasion']:>11.4f}")

_a4_df = pd.DataFrame(_a4_rows)
_a4_df.to_csv("/kaggle/working/a4_budget_calibration.csv", index=False)

# Recommendation
print("\n" + "=" * 78)
print("CALIBRATION VERDICT")
print("=" * 78)

_a4_EFFECT = 0.02  # Evasion ASR treated as a working attack
_all_ok = _a4_df[_a4_df["ALL_evasion"] >= _a4_EFFECT]
_vis_ok = _a4_df[_a4_df["VIS_evasion"] >= _a4_EFFECT]

if len(_all_ok) == 0:
    print("  The unrestricted attack never reaches a 2% evasion rate on the")
    print("  surrogate, even at eps = 1.00 (a full-magnitude modulation).")
    print("  Consequences that must be stated rather than worked around:")
    print("   * a null result on the language models would be uninformative;")
    print("   * this Random Forest is extremely stable under proportional")
    print("     perturbation of its inputs, which is itself a finding worth")
    print("     reporting, but it is a finding about the surrogate.")
    print("  Options: raise the epsilon grid further, or switch the threat")
    print("  model to an unbounded-but-sparse attack (few features, large")
    print("  change) which is a different and separately defensible setting.")
    e1_EPSILONS_SUGGESTED = [0.25, 0.50, 1.00]
else:
    _eps_min = float(_all_ok["eps"].min())
    print(f"  Unrestricted attack becomes effective at eps = {_eps_min:.2f} "
          f"(evasion {float(_all_ok['ALL_evasion'].iloc[0]):.4f}).")
    _cands = [e for e in _a4_grid if e >= _eps_min][:3]
    if len(_cands) < 2:
        # The attack only became effective at the top of the grid; extend upward rather than repeating
        _cands = sorted({_eps_min, _eps_min * 2, _eps_min * 4})
    e1_EPSILONS_SUGGESTED = _cands
    print(f"  Suggested grid for E1: {e1_EPSILONS_SUGGESTED}")

if len(_vis_ok) == 0:
    print(f"\n  The VIS-restricted attack never reaches 2% evasion on the")
    print(f"  surrogate either. With only {_a4_nmin} of {_a4_nfeat} features inside the")
    print("  effective context, the visible subset may simply not carry enough")
    print("  signal to flip this classifier. E1 can still be run, but a null")
    print("  VIS result must then be reported as INCONCLUSIVE — the design")
    print("  cannot separate model robustness from an unattackable subset.")
else:
    print(f"\n  VIS-restricted attack becomes effective at eps = "
          f"{float(_vis_ok['eps'].min()):.2f}: the visible subset does carry")
    print("  enough signal to move the surrogate, so a null VIS result on a")
    print("  language model would be attributable to the model.")

print("\n  Set e1_EPSILONS in Cell B to the suggested grid before running it.")
print(f"  Saved -> /kaggle/working/a4_budget_calibration.csv")
