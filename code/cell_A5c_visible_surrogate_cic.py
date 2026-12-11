# Visible-space surrogate
import numpy as np, pandas as pd, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

print("=" * 78)
print("A5c — VISIBLE-SPACE SURROGATE (CICIoT2023)")
print("=" * 78)

a5c_t0 = time.time()
a5c_X_tr = np.asarray(X_c_train, dtype=np.float32)
a5c_y_tr = np.asarray(y_c_train)
a5c_X_te = np.asarray(X_c_test,  dtype=np.float32)
a5c_y_te = np.asarray(y_c_test)
a5c_mode  = globals().get("EX_SCALE_MODE", "prop")
a5c_delta = globals().get("e1_REL_DELTA", 1e-5)

# A5.1 Effective context (recomputed so this cell is self-contained)
a5c_vis = {}
for _n, _i in llm_results_cic.items():
    _t = AutoTokenizer.from_pretrained(_i["tok_path"], trust_remote_code=True)
    if _t.pad_token is None:
        _t.pad_token = _t.eos_token
    a5c_vis[_n] = ex_visibility_report(_t, to_prompt_cic, a5c_X_te, feature_names_cic,
                                      N_FEAT_CIC, n_probe=globals().get('EX_PROBE_N', 64))
    del _t; ex_gc()
a5c_nmin = int(min(r["visible_min"] for r in a5c_vis.values()))
a5c_nmax = int(max(r["visible_max"] for r in a5c_vis.values()))
a5c_nfeat = a5c_X_te.shape[1]
a5c_masks = ex_build_masks(a5c_nfeat, a5c_nmin, a5c_nmax)
print(f"\n  VIS = features[0:{a5c_nmin}]   ({a5c_nmin}/{a5c_nfeat})")

# A5.2 How much signal survives serialization?
print("\n" + "-" * 78)
print("A5.2  Signal content by feature subset (Random Forest, identical settings)")
print("-" * 78)

a5c_subsets = {
    f"full ({a5c_nfeat})":    np.ones(a5c_nfeat, dtype=bool),
    f"visible ({a5c_nmin})":  a5c_masks["VIS"],
    f"hidden ({int(a5c_masks['HID'].sum())})": a5c_masks["HID"],
}
a5c_signal = []
a5c_models = {}
for _tag, _m in a5c_subsets.items():
    _rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    _rf.fit(a5c_X_tr[:, _m], a5c_y_tr)
    _p   = _rf.predict(a5c_X_te[:, _m])
    _acc = float(accuracy_score(a5c_y_te, _p))
    _f1  = float(f1_score(a5c_y_te, _p, zero_division=0))
    a5c_models[_tag] = (_rf, _m)
    a5c_signal.append({"subset": _tag, "n_features": int(_m.sum()),
                      "acc": _acc, "f1": _f1})
    print(f"  {_tag:<16} n={int(_m.sum()):>4}   acc={_acc:.4f}   f1={_f1:.4f}")

a5c_acc_vis = [r for r in a5c_signal if r["subset"].startswith("visible")][0]["acc"]
a5c_acc_full = [r for r in a5c_signal if r["subset"].startswith("full")][0]["acc"]
print(f"\n  The visible prefix retains {a5c_acc_vis:.4f} of the {a5c_acc_full:.4f} "
      f"attainable on the full space.")
if a5c_acc_vis < 0.65:
    print("  This is close to chance on a balanced split. The language models'")
    print("  reported accuracy cannot be explained by the content of these")
    print("  features alone, and the manuscript must address what else the")
    print("  prompt conveys (ordering, formatting, magnitude cues) before")
    print("  attributing performance to the serialised measurements.")
elif a5c_acc_vis > 0.95:
    print("  Nearly all discriminative information is already present in the")
    print("  visible prefix, so truncation costs little detection signal — a")
    print("  point worth stating explicitly, since it is not obvious a priori.")
else:
    print("  The visible prefix carries partial signal: truncation costs")
    print("  measurable accuracy, which bounds what any prompt-based classifier")
    print("  can achieve under this serialisation.")

# A5.3 The visible-space surrogate
rf_vis_cic, _a5_vis_mask = a5c_models[f"visible ({a5c_nmin})"]
print("\n" + "-" * 78)
print("A5.3  Attack effectiveness in the visible space")
print("-" * 78)


def a5c_embed(X_sub, X_ref):
    """Place a perturbed visible block back into the full feature matrix."""
    out = X_ref.copy()
    out[:, :a5c_nmin] = X_sub
    return out


a5c_Xv        = a5c_X_te[:, :a5c_nmin]
a5c_scales_v, _ = ex_feature_scales(a5c_Xv, mode=a5c_mode)
a5c_mask_v    = np.ones(a5c_nmin, dtype=bool)
a5c_Xv_min, a5c_Xv_max = a5c_Xv.min(0), a5c_Xv.max(0)

# The probe step must be calibrated INSIDE the subspace being attacked.
a5c_probe = ex_probe_report(a5c_Xv, rf_vis_cic, a5c_mask_v, a5c_scales_v,
                           rel_deltas=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
                           n_sample=200, seed=0)
print(f"  probe sweep inside the visible subspace:")
for _p in a5c_probe:
    print(f"    rel_delta={_p['rel_delta']:.0e}  density={_p['density_masked']:.3f}")
_ok = [p for p in a5c_probe if p["density_masked"] >= 0.05]
a5c_delta_v = float(_ok[0]["rel_delta"]) if _ok else float(a5c_probe[-1]["rel_delta"])
print(f"  selected rel_delta (visible space) = {a5c_delta_v:.0e}"
      f"{'' if _ok else '   [no step reached 5%; using the largest tested]'}")

a5c_grad_v = ex_rf_grad_sign_scaled(a5c_Xv, rf_vis_cic, a5c_mask_v, a5c_scales_v, a5c_delta_v)
_a5_scales_full, _ = ex_feature_scales(a5c_X_te, mode=a5c_mode)
_a5_grad_full_vis = ex_rf_grad_sign_scaled(a5c_X_te, rf_model_cic, a5c_masks["VIS"],
                                           _a5_scales_full, a5c_delta)
print(f"\n  gradient density on visible coordinates:")
print(f"    from the visible-space surrogate : {(a5c_grad_v != 0).mean():.3f}")
print(f"    from the full-space surrogate    : "
      f"{(_a5_grad_full_vis[:, :a5c_nmin] != 0).mean():.3f}")
print("  The second figure is the one that made the published VIS arm vacuous:")
print("  the full-space surrogate is flat exactly where the targets can see.")

a5c_pc_vis  = rf_vis_cic.predict(a5c_Xv)
a5c_acc0    = float(accuracy_score(a5c_y_te, a5c_pc_vis))
a5c_pc_full = rf_model_cic.predict(a5c_X_te)
a5c_acc0_f  = float(accuracy_score(a5c_y_te, a5c_pc_full))

print(f"\n  {'eps':>6}{'rf_vis_cic acc':>12}{'delta':>9}{'evasion':>10}"
      f"{'rf_full acc':>13}{'delta':>9}")
print("  " + "-" * 60)
a5c_rows, a5c_adv = [], {}
for _eps in (0.01, 0.05, 0.10, 0.25, 0.50, 1.00):
    _Xv_adv = ex_fgsm_scaled(a5c_Xv, a5c_grad_v, _eps, a5c_mask_v,
                             a5c_Xv_min, a5c_Xv_max, a5c_scales_v)
    _X_adv  = a5c_embed(_Xv_adv, a5c_X_te)
    a5c_adv[_eps] = _X_adv

    _p_v = rf_vis_cic.predict(_Xv_adv)
    _a_v = float(accuracy_score(a5c_y_te, _p_v))
    _e_v = ex_asr_by_class(a5c_y_te, a5c_pc_vis, _p_v)["evasion_asr"]
    _p_f = rf_model_cic.predict(_X_adv)
    _a_f = float(accuracy_score(a5c_y_te, _p_f))

    a5c_rows.append({"eps": _eps, "rf_vis_acc": _a_v, "rf_vis_delta": _a_v - a5c_acc0,
                    "rf_vis_evasion": _e_v, "rf_full_acc": _a_f,
                    "rf_full_delta": _a_f - a5c_acc0_f})
    print(f"  {_eps:>6.2f}{_a_v:>12.4f}{_a_v - a5c_acc0:>+9.4f}{_e_v:>10.4f}"
          f"{_a_f:>13.4f}{_a_f - a5c_acc0_f:>+9.4f}")

a5c_df = pd.DataFrame(a5c_rows)
a5c_df.to_csv("/kaggle/working/a5c_visible_surrogate_cic.csv", index=False)

# A5.4 Verdict
print("\n" + "=" * 78)
print("A5 VERDICT")
print("=" * 78)
a5c_eff = a5c_df[a5c_df["rf_vis_evasion"] >= 0.02]
if len(a5c_eff):
    a5c_EPS_VIS = float(a5c_eff["eps"].min())
    print(f"  A surrogate fitted to the visible prefix is attackable from "
          f"eps = {a5c_EPS_VIS:.2f}")
    print(f"  (evasion {float(a5c_eff['rf_vis_evasion'].iloc[0]):.4f}).")
    print("  The visible subset therefore does admit adversarial directions, and")
    print("  a language model that is unaffected by them is exhibiting a property")
    print("  of the model rather than an artefact of the observation space.")
    print("  Use rf_vis_cic as the surrogate for the VIS variant in E1, with")
    print(f"  rel_delta = {a5c_delta_v:.0e} in that subspace.")
else:
    a5c_EPS_VIS = None
    print("  Even a surrogate fitted directly to the visible prefix cannot be")
    print("  driven to a 2% evasion rate. Two readings are consistent with this:")
    print("   * the visible features do not separate the classes strongly enough")
    print("     for small proportional perturbations to cross the boundary;")
    print("   * or the boundary in that subspace is far from the data.")
    print("  Either way the VIS arm of E1 cannot discriminate H1 from H2 and")
    print("  must be reported as inconclusive. The informative result is then")
    print("  A5.2 itself: how little of the feature space the models observe.")

print(f"\n  Signal summary for the manuscript:")
for _r in a5c_signal:
    print(f"    {_r['subset']:<16} acc={_r['acc']:.4f}")
with open("/kaggle/working/a5c_visible_surrogate_cic.json", "w") as _f:
    json.dump({"n_visible_min": a5c_nmin, "n_visible_max": a5c_nmax,
               "n_features": a5c_nfeat, "scale_mode": a5c_mode,
               "rel_delta_full_space": a5c_delta,
               "rel_delta_visible_space": a5c_delta_v,
               "probe_sweep_visible": a5c_probe,
               "signal_by_subset": a5c_signal,
               "eps_effective_visible": a5c_EPS_VIS,
               "per_model_visibility": a5c_vis}, _f, indent=2)
print(f"\n  Saved -> a5c_visible_surrogate_cic.csv, a5c_visible_surrogate_cic.json")
print(f"A5 completed in {(time.time() - a5c_t0)/60:.1f} min")
