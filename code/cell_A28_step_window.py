# The observation window and the window-fitted surrogate
import os, json
import numpy as np
from transformers import AutoTokenizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("=" * 78)
print("STEP 9 — observation window and window-fitted surrogate")
print("=" * 78)

_probe_n = globals().get("EX_PROBE_N", 64)
_X = np.asarray(X_test, dtype=np.float32)

vis_report = {}
print(f"\n  probing {_probe_n} rows per tokeniser "
      f"(the minimum depends on this count and is reported with it)\n")
print(f"  {'model':<16}{'min':>6}{'median':>8}{'max':>6}{'tok med':>9}{'tok max':>9}")
for _name in llm_results:
    _tok = AutoTokenizer.from_pretrained(llm_results[_name]["tok_path"],
                                         trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _r = ex_visibility_report(_tok, to_prompt, _X, feature_names, N_FEAT,
                              n_probe=_probe_n, seed=0)
    vis_report[_name] = _r
    print(f"  {_name:<16}{_r['visible_min']:>6}{_r['visible_median']:>8.1f}"
          f"{_r['visible_max']:>6}{_r['tokens_median']:>9.0f}{_r['tokens_max']:>9d}")
    del _tok

n_vis_min = min(r["visible_min"] for r in vis_report.values())
n_vis_max = max(r["visible_max"] for r in vis_report.values())
assert n_vis_min >= 1, "no feature survives truncation; check the prompt template"

e1_masks     = ex_build_masks(_X.shape[1], n_vis_min, n_vis_max)
e1_nvis_cols = int(e1_masks["VIS"].sum())

print(f"\n  VIS   [0, {n_vis_min})            {int(e1_masks['VIS'].sum()):>4d} features "
      f"— read by every model")
print(f"  AMBIG [{n_vis_min}, {n_vis_max})           "
      f"{int(e1_masks['AMBIG'].sum()):>4d} features — read by some; attacked by neither arm")
print(f"  HID   [{n_vis_max}, {_X.shape[1]})          "
      f"{int(e1_masks['HID'].sum()):>4d} features — read by none")

# The window-fitted surrogate
rf_vis = RandomForestClassifier(n_estimators=100, random_state=42,
                                n_jobs=-1).fit(X_train[:, :e1_nvis_cols], y_train)
_acc_vis  = accuracy_score(y_test, rf_vis.predict(_X[:, :e1_nvis_cols]))
_acc_full = accuracy_score(y_test, rf_model.predict(_X))
print(f"\n  rf_vis  ({e1_nvis_cols} features) test accuracy : {_acc_vis:.4f}")
print(f"  rf_model ({_X.shape[1]} features) test accuracy : {_acc_full:.4f}")
print(f"  cost of the window to a classical model          : "
      f"{_acc_full - _acc_vis:+.4f}")

# Probe step for the visible space
_XV = _X[:, :e1_nvis_cols]
_SV, _ = ex_feature_scales(_XV, mode=globals().get("EX_SCALE_MODE", "prop"))
_mask_v = np.ones(e1_nvis_cols, dtype=bool)
print(f"\n  {'rel_delta':>10}{'grad density (visible surrogate)':>34}")
_best = None
for _d in (1e-4, 1e-3, 1e-2, 1e-1):
    _g = ex_rf_grad_sign_scaled(_XV[:200], rf_vis, _mask_v, _SV[:200], _d)
    _dens = float((_g != 0).mean())
    print(f"  {_d:>10.0e}{_dens:>34.3f}")
    if _best is None and _dens >= 0.05:
        _best = _d
a5_delta_v = _best if _best is not None else 1e-1
print(f"\n  selected a5_delta_v = {a5_delta_v:.0e}"
      f"{'' if _best is not None else '   (no step reached 5% density — VIS results will be weak)'}")

e1_REL_DELTA = globals().get("e1_REL_DELTA", 1e-2)
json.dump({"probe_rows": _probe_n, "per_model": vis_report,
           "n_visible_min": n_vis_min, "n_visible_max": n_vis_max,
           "n_ambiguous": int(e1_masks["AMBIG"].sum()),
           "n_features_total": int(_X.shape[1]),
           "n_features_prompt": int(N_FEAT),
           "rf_vis_acc": float(_acc_vis), "rf_full_acc": float(_acc_full),
           "a5_delta_v": float(a5_delta_v), "e1_REL_DELTA": float(e1_REL_DELTA)},
          open(os.path.join(globals().get("REG_WORK", "/kaggle/working"),
                            "a28_window.json"), "w"), indent=2)
print("  recorded -> a28_window.json")
