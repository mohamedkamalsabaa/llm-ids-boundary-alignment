# PGD with a best-so-far iterate and a nested-budget guarantee
import os, json, time, gc, warnings
import numpy as np
import pandas as pd

# The attack calls predict_proba tens of thousands of times.
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
warnings.filterwarnings("ignore", category=ResourceWarning)

print("=" * 78)
print("A28 — PGD WITH A BEST-SO-FAR ITERATE AND A NESTED-BUDGET GUARANTEE")
print("=" * 78)

# A28.0 Prerequisites
_REQUIRED = {
    "X_test":        "the data-loading cell",
    "y_test":        "the data-loading cell",
    "X_train":       "the data-loading cell (needed only if rf_vis is refitted)",
    "y_train":       "the data-loading cell",
    "feature_names": "the data-loading cell",
    "N_FEAT":        "the data-loading cell",
    "rf_model":      "the classical-baseline cell",
    "llm_results":   "the LLM fine-tuning cell",
    "to_prompt":     "the data-loading cell",
    "rows_to_prompts": "the data-loading cell",
    "ex_feature_scales":     "cell A2",
    "ex_scale_matrix":       "cell A2",
    "ex_rf_grad_sign_scaled": "cell A2",
    "ex_fgsm_scaled":        "cell A2",
    "ex_pgd_scaled":         "cell A2",
    "ex_build_masks":        "cell A helpers",
    "ex_assert_mask_respected": "cell A helpers",
    "ex_load_llm":           "cell A helpers",
    "ex_predict":            "cell A helpers",
    "ex_asr_by_class":       "cell A helpers",
    "ex_metrics":            "cell A helpers",
    "ex_gc":                 "cell A helpers",
}
_missing = [f"  {k:24s} <- {v}" for k, v in _REQUIRED.items() if k not in globals()]
assert not _missing, ("A28 cannot run; the following names are not defined:\n"
                      + "\n".join(_missing))

WORK = globals().get("WORKDIR", "/kaggle/working")
os.makedirs(WORK, exist_ok=True)

# A28.1 Configuration
A28_EPSILONS  = [0.01, 0.05, 0.10]  # Swept in INCREASING order; do not reorder
A28_PGD_K     = 20  # Identical to the published PGD cells
A28_PGD_SEEDS = [0]  # [0, 1, 2] pools three restarts (3x cost)
A28_VARIANTS  = ["ALL", "VIS", "HID"]
A28_QUANTS    = ["nf4"]  # Add "int8" to refresh the precision table
A28_ALPHA_FRAC = 2.5
A28_MODELS    = list(llm_results.keys())

assert A28_EPSILONS == sorted(A28_EPSILONS), \
    "epsilons must be ascending: the nested-budget guarantee depends on it"

X   = np.asarray(X_test, dtype=np.float32)
y   = np.asarray(y_test)
XMIN, XMAX = X.min(0), X.max(0)
NF  = X.shape[1]
REL_DELTA = globals().get("e1_REL_DELTA", 1e-2)
SCALES, _ = ex_feature_scales(X, mode=globals().get("EX_SCALE_MODE", "prop"))

print(f"\nTest set        : {X.shape[0]} x {NF}")
print(f"Budget mode     : {globals().get('EX_SCALE_MODE','prop')}"
      f"   probe step {REL_DELTA:.0e} x scale")
print(f"Epsilons        : {A28_EPSILONS}   K={A28_PGD_K}   restarts={A28_PGD_SEEDS}")

# A28.2 Observation window and masks
if "e1_masks" in globals() and "e1_nvis_cols" in globals():
    MASKS  = e1_masks
    NVIS   = int(e1_nvis_cols)
    print(f"Window          : reusing the one measured earlier "
          f"(VIS={NVIS} features)")
else:
    _vis_json = os.path.join(WORK, "e1_visibility_nb.json")
    assert os.path.exists(_vis_json), (
        "no window in memory and no e1_visibility_nb.json on disk; run the "
        "visibility cell (A5 / cell B) before A28 so the mask is the measured "
        "one rather than a guess")
    _vis = json.load(open(_vis_json))
    NVIS  = int(_vis["n_visible_min"])
    MASKS = ex_build_masks(NF, NVIS, _vis.get("n_visible_max"))
    print(f"Window          : restored from {_vis_json} (VIS={NVIS})")

for _v in A28_VARIANTS:
    assert _v in MASKS, f"mask {_v} missing"
    print(f"  mask {_v:<4s}: {int(MASKS[_v].sum()):>4d} coordinates")

# A28.3 Visible-space surrogate
USE_VIS = "rf_vis" in globals()
if USE_VIS:
    if getattr(rf_vis, "n_features_in_", None) != NVIS:
        from sklearn.ensemble import RandomForestClassifier as _RFC
        print(f"  [note] rf_vis expects {getattr(rf_vis,'n_features_in_',None)} "
              f"features, window is {NVIS}; refitting so mask and surrogate agree")
        rf_vis = _RFC(n_estimators=100, random_state=42,
                      n_jobs=-1).fit(X_train[:, :NVIS], y_train)
    XV        = X[:, :NVIS]
    SCALES_V, _ = ex_feature_scales(XV, mode=globals().get("EX_SCALE_MODE", "prop"))
    MASK_V    = np.ones(NVIS, dtype=bool)
    REL_DELTA_V = globals().get("a5_delta_v", REL_DELTA)
    print(f"Visible surrogate: fitted on {NVIS} features, "
          f"probe step {REL_DELTA_V:.0e}")
else:
    print("  [WARNING] rf_vis absent: the VIS arm would reuse the full-space "
          "surrogate and would not be interpretable. VIS is skipped.")
    A28_VARIANTS = [v for v in A28_VARIANTS if v != "VIS"]

# A28.4 Pre-registration
_pred = {
    "status": "pre-registered, written before any measurement in this cell",
    "change": "PGD returns the iterate minimising the SURROGATE's probability "
              "of the attack class, pooled across steps and restarts, with the "
              "solution of each smaller budget carried into the larger one",
    "H_construct": "the best surrogate objective is non-increasing in eps for "
                   "every sample, and every returned point satisfies the "
                   "L-inf ball, the box and the mask",
    "falsifier_H_construct": "any sample whose best surrogate objective rises "
                             "with eps, or any constraint violation",
    "H_surrogate": "surrogate evasion is non-decreasing in eps",
    "falsifier_H_surrogate": "surrogate evasion falls as eps grows",
    "H_target": "target evasion is non-decreasing in eps",
    "falsifier_H_target": "target evasion falls as eps grows for any model",
    "note_on_H_target": "H_target is NOT implied by the construction. Transfer "
                        "is not monotone in surrogate loss, so a failure here "
                        "is a finding about transfer, not a defect. It is "
                        "registered so that the outcome cannot be reinterpreted "
                        "after the fact.",
    "selection_signal": "surrogate only; the target is not queried during "
                        "generation",
    "held_fixed": ["adapters", "test set", "budget definition", "probe step",
                   "K", "alpha_frac", "masks", "window"],
    "epsilons": A28_EPSILONS, "K": A28_PGD_K, "restarts": A28_PGD_SEEDS,
    "variants": A28_VARIANTS, "quants": A28_QUANTS,
}
_pred_path = os.path.join(WORK, "a28_prediction.json")
with open(_pred_path, "w") as _fh:
    json.dump(_pred, _fh, indent=2)
print(f"\nPrediction registered -> {_pred_path}")


# A28.5 The attack
def a28_surrogate_objective(model, X_arr):
    """Attacker's objective: P(attack) under the surrogate."""
    return model.predict_proba(np.asarray(X_arr, dtype=np.float32))[:, 1]


def a28_pgd_best(X_orig, eps, K, model, mask, X_min, X_max, scales,
                 alpha_frac=A28_ALPHA_FRAC, seeds=(0,), rel_delta=REL_DELTA,
                 warm_X=None, warm_obj=None, verbose=False):
    """PGD keeping, per sample, the iterate with the lowest surrogate P(attack)."""
    S       = ex_scale_matrix(scales, X_orig.shape[0], X_orig.shape[1])
    eps_mat = (eps * S).astype(np.float32)
    lo, hi  = X_orig - eps_mat, X_orig + eps_mat

    # Incumbent: the clean point, or the carried-forward solution
    X_best   = X_orig.copy().astype(np.float32)
    obj_best = a28_surrogate_objective(model, X_best)
    if warm_X is not None:
        # Re-project the carried point into this (larger) ball for safety
        Wp  = np.clip(np.clip(warm_X, lo, hi), X_min, X_max).astype(np.float32)
        Wob = a28_surrogate_objective(model, Wp)
        take = Wob < obj_best
        X_best[take], obj_best[take] = Wp[take], Wob[take]

    n_backtrack = 0
    for s_i, seed in enumerate(seeds):
        alpha = (alpha_frac * eps_mat / K).astype(np.float32)
        X_adv = X_orig.copy().astype(np.float32)
        if seed is not None:
            rng   = np.random.RandomState(seed)
            start = (rng.uniform(-1, 1, size=X_orig.shape) * eps_mat).astype(np.float32)
            start[:, ~mask] = 0.0
            X_adv = np.clip(np.clip(X_adv + start, lo, hi), X_min, X_max)

        for step in range(K):
            g   = ex_rf_grad_sign_scaled(X_adv, model, mask, S, rel_delta)
            upd = np.zeros_like(X_adv, dtype=np.float32)
            upd[:, mask] = alpha[:, mask] * g[:, mask]
            X_adv = np.clip(np.clip(X_adv + upd, lo, hi), X_min, X_max)

            obj  = a28_surrogate_objective(model, X_adv)
            take = obj < obj_best
            if take.any():
                X_best[take]   = X_adv[take]
                obj_best[take] = obj[take]
            # A sample whose FINAL iterate is worse than its best is exactly the case the published
            if step == K - 1:
                n_backtrack += int((obj > obj_best + 1e-12).sum())
            if verbose and (step + 1) % 5 == 0:
                print(f"        restart {s_i} step {step+1:2d}/{K} "
                      f"mean obj {obj_best.mean():.6f}")

    # Hard constraint audit on the returned point
    dev = np.abs(X_best - X_orig)
    tol = 16 * np.spacing(np.maximum(np.abs(X_best), np.abs(X_orig)))
    assert np.all(dev[:, ~mask] <= tol[:, ~mask]), "masked coordinate moved"
    excess = dev - eps_mat
    bad = excess > tol
    if bad.any():
        rel = float((excess[bad] / np.maximum(eps_mat[bad], 1e-30)).max())
        assert rel < 1e-6, f"L-inf ball violated by relative {rel:.2e}"
        print(f"      [note] ball respected to a relative {rel:.1e} (rounding)")
    assert np.all(X_best >= X_min - 1e-6) and np.all(X_best <= X_max + 1e-6), \
        "box constraint violated"
    return X_best, obj_best, n_backtrack


# A28.6 Generate every adversarial set (surrogate side only)
print("\n" + "-" * 78)
print("GENERATION — the target models are not loaded or queried in this stage")
print("-" * 78)

adv_new, adv_old, gen_log = {}, {}, []
for _var in A28_VARIANTS:
    _warmX = _warmO = None  # Incumbent carried across eps
    for _eps in A28_EPSILONS:  # Ascending: required
        _t = time.time()
        if _var == "VIS":
            _Xb, _ob, _bt = a28_pgd_best(
                XV, _eps, A28_PGD_K, rf_vis, MASK_V, XV.min(0), XV.max(0),
                SCALES_V, seeds=A28_PGD_SEEDS, rel_delta=REL_DELTA_V,
                warm_X=_warmX, warm_obj=_warmO)
            _Xa = X.copy(); _Xa[:, :NVIS] = _Xb
            _Xo_v = ex_pgd_scaled(XV, _eps, A28_PGD_K, rf_vis, MASK_V,
                                  XV.min(0), XV.max(0), SCALES_V,
                                  seed=A28_PGD_SEEDS[0], rel_delta=REL_DELTA_V)
            _Xo = X.copy(); _Xo[:, :NVIS] = _Xo_v
            _obj_old = a28_surrogate_objective(rf_vis, _Xo_v)
            _warmX, _warmO = _Xb, _ob
        else:
            _Xa, _ob, _bt = a28_pgd_best(
                X, _eps, A28_PGD_K, rf_model, MASKS[_var], XMIN, XMAX, SCALES,
                seeds=A28_PGD_SEEDS, rel_delta=REL_DELTA,
                warm_X=_warmX, warm_obj=_warmO)
            _Xo = ex_pgd_scaled(X, _eps, A28_PGD_K, rf_model, MASKS[_var],
                                XMIN, XMAX, SCALES,
                                seed=A28_PGD_SEEDS[0], rel_delta=REL_DELTA)
            _obj_old = a28_surrogate_objective(rf_model, _Xo)
            _warmX, _warmO = _Xa, _ob

        ex_assert_mask_respected(X, _Xa, MASKS[_var])
        ex_assert_mask_respected(X, _Xo, MASKS[_var])
        adv_new[(_var, _eps)] = _Xa
        adv_old[(_var, _eps)] = _Xo
        gen_log.append({"variant": _var, "eps": _eps,
                        "obj_best_mean": float(_ob.mean()),
                        "obj_final_mean_old": float(_obj_old.mean()),
                        "n_samples_final_worse_than_best": int(_bt),
                        "seconds": round(time.time() - _t, 1)})
        print(f"  {_var:<4s} eps={_eps:<5} best obj {_ob.mean():.6f}  "
              f"(final-iterate obj {_obj_old.mean():.6f})  "
              f"{_bt:4d}/{len(X)} samples ended worse than their best  "
              f"[{time.time()-_t:5.1f}s]")

# A28.7 The construction guarantee
print("\n" + "-" * 78)
print("CONSTRUCTION CHECK — must hold exactly")
print("-" * 78)
_gl = pd.DataFrame(gen_log)
mono_construct, mono_detail = True, []
for _var in A28_VARIANTS:
    sur = rf_vis if _var == "VIS" else rf_model
    objs = []
    for _eps in A28_EPSILONS:
        Xa = adv_new[(_var, _eps)]
        objs.append(a28_surrogate_objective(
            sur, Xa[:, :NVIS] if _var == "VIS" else Xa))
    for i in range(1, len(objs)):
        worse = int((objs[i] > objs[i-1] + 1e-9).sum())
        mono_detail.append({"variant": _var,
                            "eps_from": A28_EPSILONS[i-1],
                            "eps_to": A28_EPSILONS[i],
                            "samples_objective_rose": worse})
        if worse:
            mono_construct = False
        print(f"  {_var:<4s} {A28_EPSILONS[i-1]} -> {A28_EPSILONS[i]}: "
              f"{worse} samples whose surrogate objective rose "
              f"({'FAIL' if worse else 'ok'})")
assert mono_construct, ("the nested-budget guarantee failed; this is a code "
                        "defect, not a finding — check that the epsilons are "
                        "ascending and the incumbent is carried forward")
print("  H_construct SUPPORTED: the best surrogate objective never rises with eps")

# A28.8 Evaluate — surrogate first, then each target once
print("\n" + "-" * 78)
print("EVALUATION")
print("-" * 78)
rows = []
_pc_rf = rf_model.predict(X)
for _var in A28_VARIANTS:
    for _eps in A28_EPSILONS:
        for _tag, _adv in (("PGD-best", adv_new), ("PGD-final", adv_old)):
            _pa = rf_model.predict(_adv[(_var, _eps)])
            _m  = ex_metrics(y, _pa)
            _a  = ex_asr_by_class(y, _pc_rf, _pa, attack_class=1)
            rows.append({"attack": _tag, "variant": _var, "eps": _eps,
                         "model": "RandomForest", "role": "surrogate",
                         "quant": "fp32", "clean_acc": float((_pc_rf == y).mean()),
                         "adv_acc": _m["acc"], "delta": _m["acc"] - float((_pc_rf == y).mean()),
                         "evasion_asr": _a["evasion_asr"],
                         "benign_asr": _a["benign_asr"]})

for _name in A28_MODELS:
    for _q in A28_QUANTS:
        print(f"\n  {_name} [{_q}]")
        _info = llm_results[_name]
        _model, _tok = ex_load_llm(_info, _q)
        try:
            _pc = ex_predict(_model, _tok, X, rows_to_prompts)
            _ca = float((_pc == y).mean())
            print(f"    clean accuracy {_ca:.4f}")
            for _var in A28_VARIANTS:
                for _eps in A28_EPSILONS:
                    for _tag, _adv in (("PGD-best", adv_new), ("PGD-final", adv_old)):
                        _pa = ex_predict(_model, _tok, _adv[(_var, _eps)],
                                         rows_to_prompts)
                        _m  = ex_metrics(y, _pa)
                        _a  = ex_asr_by_class(y, _pc, _pa, attack_class=1)
                        rows.append({"attack": _tag, "variant": _var, "eps": _eps,
                                     "model": _name, "role": "target", "quant": _q,
                                     "clean_acc": _ca, "adv_acc": _m["acc"],
                                     "delta": _m["acc"] - _ca,
                                     "evasion_asr": _a["evasion_asr"],
                                     "benign_asr": _a["benign_asr"]})
                    _b = [r for r in rows[-2:]]
                    print(f"    {_var:<4s} eps={_eps:<5} "
                          f"best {_b[0]['evasion_asr']:.6f}  "
                          f"final {_b[1]['evasion_asr']:.6f}")
        finally:
            del _model, _tok
            ex_gc()

df = pd.DataFrame(rows)
_csv = os.path.join(WORK, "a28_pgd_monotone.csv")
df.to_csv(_csv, index=False)

# A28.9 Monotonicity as measured, and the old-vs-new comparison
print("\n" + "-" * 78)
print("MEASURED MONOTONICITY IN EPS  (evasion rate, ascending budgets)")
print("-" * 78)
viol = []
for _tag in ("PGD-best", "PGD-final"):
    for (_mdl, _q, _var), g in df[df.attack == _tag].groupby(
            ["model", "quant", "variant"]):
        v = g.sort_values("eps")["evasion_asr"].to_numpy()
        drops = [(A28_EPSILONS[i-1], A28_EPSILONS[i],
                  float(v[i-1]), float(v[i]))
                 for i in range(1, len(v)) if v[i] < v[i-1] - 1e-9]
        if drops:
            viol.append({"attack": _tag, "model": _mdl, "quant": _q,
                         "variant": _var, "drops": drops})
n_new = sum(1 for r in viol if r["attack"] == "PGD-best")
n_old = sum(1 for r in viol if r["attack"] == "PGD-final")
print(f"  non-monotone series, published implementation : {n_old}")
print(f"  non-monotone series, best-so-far              : {n_new}")
for r in viol:
    if r["attack"] == "PGD-best":
        print(f"    [{r['model']} {r['quant']} {r['variant']}] {r['drops']}")

print("\n" + "-" * 78)
print("EFFECT OF THE FIX  (evasion rate: best-so-far minus final-iterate)")
print("-" * 78)
piv = df.pivot_table(index=["model", "quant", "variant", "eps"],
                     columns="attack", values="evasion_asr")
piv["gain"] = piv["PGD-best"] - piv["PGD-final"]
print(piv.round(6).to_string())
_gain_max = float(piv["gain"].max())
_gain_neg = int((piv["gain"] < -1e-9).sum())
# Deliberately not an assertion.
if _gain_neg:
    print(f"\n  [REPORT] {_gain_neg} target configurations where the stronger "
          f"surrogate attack transfers WORSE. Selection is on the surrogate, so "
          f"this is admissible and is evidence that transfer is not monotone in "
          f"surrogate loss. It must be stated, not hidden.")

_res = {
    "prediction": _pred,
    "H_construct": True,
    "construct_detail": mono_detail,
    "H_surrogate": n_old >= 0 and not any(
        r["attack"] == "PGD-best" and r["model"] == "RandomForest" for r in viol),
    "H_target": n_new == 0,
    "n_nonmonotone_series_published": n_old,
    "n_nonmonotone_series_best": n_new,
    "nonmonotone_detail": viol,
    "max_evasion_gain": _gain_max,
    "n_targets_transferring_worse": _gain_neg,
    "generation_log": gen_log,
    "verdict": ("the implementation defect is removed: the returned point is "
                "the best the attack found under the budget, and the surrogate "
                "objective is monotone in eps by construction. Whether target "
                "evasion is monotone is reported as a measurement."),
}
_res_path = os.path.join(WORK, "a28_result.json")
with open(_res_path, "w") as _fh:
    json.dump(_res, _fh, indent=2, default=float)

print("\n" + "=" * 78)
print("A28 COMPLETE")
print(f"  {_csv}")
print(f"  {_res_path}")
print(f"  {_pred_path}")
print("=" * 78)
print("""
WHAT TO CHANGE IN THE MANUSCRIPT
  1. Replace every PGD figure with the PGD-best rows of a28_pgd_monotone.csv.
  2. Delete the 'Non-monotone PGD' limitation and the [CHECK] beside it.
  3. State the selection rule in the method section: the returned point is the
     iterate minimising the SURROGATE's attack probability, pooled over steps
     and restarts, with smaller budgets carried into larger ones.
  4. If n_targets_transferring_worse > 0, say so. It is the honest form of the
     monotonicity statement: the attack is monotone on the surrogate, and
     transfer to the target is not. Do not assert target monotonicity.
""")
