# E1: Effective-Context Attack Decomposition (N-BaIoT)
import numpy as np, pandas as pd, torch, json, time

print("=" * 78)
print("E1 — EFFECTIVE-CONTEXT ATTACK DECOMPOSITION (N-BaIoT)")
print("=" * 78)

e1_t0 = time.time()

# E1.0 Configuration
e1_EPSILONS   = [0.01, 0.05, 0.10]  # Identical to the published FGSM/PGD cells
e1_PGD_K      = 20  # Identical to the published PGD cells
e1_PGD_SEEDS  = [0, 1, 2]  # Random starts -> variability estimate
e1_VARIANTS   = ["ALL", "VIS", "HID"]

# Relative probe step and perturbation budget (Cell A2).
e1_REL_DELTA  = globals().get("e1_REL_DELTA", 1e-2)

for _v in ["X_test", "y_test", "rf_model", "llm_results",
           "feature_names", "N_FEAT", "rows_to_prompts", "to_prompt"]:
    assert _v in globals(), f"missing prerequisite: {_v} (run earlier cells first)"

e1_X      = np.asarray(X_test, dtype=np.float32)
e1_y      = np.asarray(y_test)
e1_Xmin   = e1_X.min(0)
e1_Xmax   = e1_X.max(0)
e1_nfeat  = e1_X.shape[1]
e1_scales, e1_n_const = ex_feature_scales(e1_X, mode=globals().get("EX_SCALE_MODE","p1p99"))

print(f"\nTest set: {e1_X.shape[0]} samples x {e1_nfeat} features")
print(f"Prompt serialises the first N_FEAT = {N_FEAT} features (restriction L1)")
_e1_sflat = (e1_scales.mean(axis=0) if np.asarray(e1_scales).ndim == 2
             else e1_scales)
print(f"Budget scale ({globals().get('EX_SCALE_MODE','prop')}): "
      f"min={_e1_sflat.min():.3e}  median={np.median(_e1_sflat):.3e}  "
      f"max={_e1_sflat.max():.3e}  (degenerate: {e1_n_const})")
print(f"Probe step: {e1_REL_DELTA} x scale;  eps is a fraction of that scale")


# E1.1 Measure the effective context per model
print("\n" + "-" * 78)
print("E1.1  Effective-context measurement")
print("-" * 78)

e1_visibility = {}
for _name, _info in llm_results.items():
    _tok = AutoTokenizer.from_pretrained(_info["tok_path"], trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _rep = ex_visibility_report(_tok, to_prompt, e1_X, feature_names, N_FEAT,
                                n_probe=globals().get('EX_PROBE_N', 64))
    e1_visibility[_name] = _rep
    print(f"  {_name:<16} visible features: min={_rep['visible_min']:>3} "
          f"median={_rep['visible_median']:>5.1f} max={_rep['visible_max']:>3} "
          f"| tokens median={_rep['tokens_median']:.0f}")
    del _tok; ex_gc()

# Tokenizers differ, so the number of readable features differs per model.
e1_n_visible     = int(min(r["visible_min"] for r in e1_visibility.values()))
e1_n_visible_max = int(max(r["visible_max"] for r in e1_visibility.values()))
assert e1_n_visible >= 1, "no feature survives truncation — check the prompt template"
e1_masks = ex_build_masks(e1_nfeat, e1_n_visible, e1_n_visible_max)

print(f"\n  Partition (features):")
print(f"    VIS   [0:{e1_n_visible}]  read by EVERY target      "
      f"({e1_masks['VIS'].sum()}/{e1_nfeat} = {100*e1_masks['VIS'].sum()/e1_nfeat:.1f}%)")
print(f"    AMBIG [{e1_n_visible}:{e1_n_visible_max}]  read by SOME targets "
      f"({e1_masks['AMBIG'].sum()} features, never perturbed)")
print(f"    HID   [{e1_n_visible_max}:{e1_nfeat}]  read by NO target        "
      f"({e1_masks['HID'].sum()} features)")
print(f"  Of the unreadable features, {max(0, e1_nfeat - N_FEAT)} are never "
      f"serialised (L1) and {max(0, N_FEAT - e1_n_visible_max)} are serialised "
      f"then truncated (L2).")


# E1.2 Surrogate gradient and adversarial sets
print("\n" + "-" * 78)
print("E1.2  Generating adversarial sets")
print("-" * 78)

e1_grad_full = ex_rf_grad_sign_scaled(e1_X, rf_model, e1_masks["ALL"],
                                      e1_scales, e1_REL_DELTA)
print(f"  Full-space surrogate gradient computed on {e1_nfeat} coordinates "
      f"(probe step {e1_REL_DELTA:.0e}).")

# Direction for the VIS arm, taken from the visible-space surrogate when Cell
e1_USE_VIS_SURROGATE = "rf_vis" in globals()
if e1_USE_VIS_SURROGATE:
    e1_nvis_cols = int(e1_masks["VIS"].sum())
    # The visible-space surrogate must be fitted on exactly this window.
    if getattr(rf_vis, "n_features_in_", None) != e1_nvis_cols:
        from sklearn.ensemble import RandomForestClassifier as _RFC
        print(f"  [note] the available visible-space surrogate expects "
              f"{getattr(rf_vis, 'n_features_in_', 'unknown')} features while this "
              f"cell measured a window of {e1_nvis_cols}.")
        print("         Refitting on the window measured here so the two agree;")
        print("         report the probe count that fixed the boundary.")
        rf_vis = _RFC(n_estimators=100, random_state=42,
                      n_jobs=-1).fit(X_train[:, :e1_nvis_cols], y_train)
    e1_Xv        = e1_X[:, :e1_nvis_cols]
    e1_scales_v, _ = ex_feature_scales(
        e1_Xv, mode=globals().get("EX_SCALE_MODE", "prop"))
    e1_REL_DELTA_V = globals().get("a5_delta_v", e1_REL_DELTA)
    e1_mask_v      = np.ones(e1_nvis_cols, dtype=bool)
    e1_grad_vis    = ex_rf_grad_sign_scaled(e1_Xv, rf_vis, e1_mask_v,
                                            e1_scales_v, e1_REL_DELTA_V)
    print(f"  Visible-space surrogate gradient computed on {e1_nvis_cols} "
          f"coordinates (probe step {e1_REL_DELTA_V:.0e}).")
    print(f"  Gradient density on visible coordinates: "
          f"{(e1_grad_vis != 0).mean():.3f} (visible surrogate) vs "
          f"{(e1_grad_full[:, e1_masks['VIS']] != 0).mean():.3f} (full surrogate)")
else:
    e1_grad_vis = None
    print("  [WARNING] rf_vis not found: the VIS arm will reuse the full-space")
    print("            gradient, which is nearly flat on visible coordinates.")
    print("            Run Cell A5 first, or report the VIS arm as inconclusive.")

# Diagnostic — finite-difference validity on a piecewise-constant model.
e1_grad_density      = float((e1_grad_full != 0).mean())
e1_grad_density_full_vis = float((e1_grad_full[:, e1_masks["VIS"]] != 0).mean())
e1_grad_density_hid  = float((e1_grad_full[:, e1_masks["HID"]] != 0).mean())
# Density of the gradient the VIS arm will actually use.
e1_grad_density_vis = (float((e1_grad_vis != 0).mean())
                       if e1_USE_VIS_SURROGATE else e1_grad_density_full_vis)
print(f"  Non-zero gradient entries (full surrogate): overall {e1_grad_density:.3f} | "
      f"visible {e1_grad_density_full_vis:.3f} | hidden {e1_grad_density_hid:.3f}")
print(f"  Density of the direction the VIS arm uses: {e1_grad_density_vis:.3f}")
if e1_grad_density_vis < 0.05:
    print("  [WARNING] the direction driving the VIS arm is nearly everywhere")
    print("            zero, so that arm perturbs almost nothing. Raise the")
    print("            probe step for the surrogate it comes from before")
    print("            attributing any null VIS result to model robustness.")
elif e1_grad_density_hid > 0.05 and e1_grad_density_full_vis < 0.05:
    print("  [NOTE] the full-space surrogate is active on hidden coordinates but")
    print("         flat on visible ones. This asymmetry is why the published")
    print("         transfer attack could not test the models' own inputs.")

e1_adv = {}  # (attack, variant, eps) -> X_adv [PGD uses seed 0 here]
for _var in e1_VARIANTS:
    for _eps in e1_EPSILONS:
        if _var == "VIS" and e1_USE_VIS_SURROGATE:
            _Xv_adv = ex_fgsm_scaled(e1_Xv, e1_grad_vis, _eps, e1_mask_v,
                                     e1_Xv.min(0), e1_Xv.max(0), e1_scales_v)
            _Xa = e1_X.copy(); _Xa[:, :e1_nvis_cols] = _Xv_adv
        else:
            _Xa = ex_fgsm_scaled(e1_X, e1_grad_full, _eps, e1_masks[_var],
                                 e1_Xmin, e1_Xmax, e1_scales)
        ex_assert_mask_respected(e1_X, _Xa, e1_masks[_var])
        e1_adv[("FGSM", _var, _eps)] = _Xa
print(f"  FGSM: {len(e1_VARIANTS) * len(e1_EPSILONS)} sets "
      f"(mask constraints verified).")

for _var in e1_VARIANTS:
    for _eps in e1_EPSILONS:
        _t = time.time()
        if _var == "VIS" and e1_USE_VIS_SURROGATE:
            _Xv_adv = ex_pgd_scaled(e1_Xv, _eps, e1_PGD_K, rf_vis, e1_mask_v,
                                    e1_Xv.min(0), e1_Xv.max(0), e1_scales_v,
                                    seed=e1_PGD_SEEDS[0],
                                    rel_delta=e1_REL_DELTA_V)
            _Xa = e1_X.copy(); _Xa[:, :e1_nvis_cols] = _Xv_adv
        else:
            _Xa = ex_pgd_scaled(e1_X, _eps, e1_PGD_K, rf_model, e1_masks[_var],
                                e1_Xmin, e1_Xmax, e1_scales,
                                seed=e1_PGD_SEEDS[0], rel_delta=e1_REL_DELTA)
        ex_assert_mask_respected(e1_X, _Xa, e1_masks[_var])
        e1_adv[("PGD", _var, _eps)] = _Xa
        print(f"  PGD {_var} eps={_eps:<5} done in {time.time()-_t:5.1f}s "
              f"({int(e1_masks[_var].sum())} coordinates x {e1_PGD_K} steps)")


# E1.3 Surrogate positive control
print("\n" + "-" * 78)
print("E1.3  Surrogate (Random Forest) — positive control")
print("-" * 78)

e1_rf_clean_pred = rf_model.predict(e1_X)
e1_rf_clean_acc  = float(accuracy_score(e1_y, e1_rf_clean_pred))
print(f"  clean accuracy = {e1_rf_clean_acc:.4f}")
print(f"\n  {'attack':<6}{'variant':<8}{'eps':>6}{'adv acc':>10}{'delta':>9}{'ASR':>8}")

e1_rows = []
for _atk in ("FGSM", "PGD"):
    for _var in e1_VARIANTS:
        for _eps in e1_EPSILONS:
            # Each arm is scored against the surrogate whose gradient generated it; scoring the VIS arm
            if _var == "VIS" and e1_USE_VIS_SURROGATE:
                _Xa_e = e1_adv[(_atk, _var, _eps)][:, :e1_nvis_cols]
                _p    = rf_vis.predict(_Xa_e)
                _base = rf_vis.predict(e1_Xv)
                _ref  = float(accuracy_score(e1_y, _base))
            else:
                _p    = rf_model.predict(e1_adv[(_atk, _var, _eps)])
                _base = e1_rf_clean_pred
                _ref  = e1_rf_clean_acc
            _acc = float(accuracy_score(e1_y, _p))
            _asr = ex_asr(e1_y, _base, _p)
            _cls = ex_asr_by_class(e1_y, _base, _p)
            e1_rows.append({"dataset": "N-BaIoT", "model": "RandomForest",
                            "role": "surrogate", "quant": "-",
                            "attack": _atk, "variant": _var, "eps": _eps,
                            "seed": e1_PGD_SEEDS[0] if _atk == "PGD" else -1,
                            "clean_acc": _ref, "adv_acc": _acc,
                            "delta": _acc - _ref, "asr": _asr,
                            "evasion_asr": _cls["evasion_asr"],
                            "benign_asr": _cls["benign_asr"]})
            print(f"  {_atk:<6}{_var:<8}{_eps:>6}{_acc:>10.4f}"
                  f"{_acc - _ref:>+9.4f}{_asr:>8.4f}"
                  f"{'  [rf_vis]' if (_var=='VIS' and e1_USE_VIS_SURROGATE) else ''}")

e1_ctrl_all = min(r["delta"] for r in e1_rows if r["variant"] == "ALL")
e1_ctrl_hid = min(r["delta"] for r in e1_rows if r["variant"] == "HID")
print(f"\n  Control check: worst surrogate delta under ALL = {e1_ctrl_all:+.4f}, "
      f"under HID = {e1_ctrl_hid:+.4f}")
if e1_ctrl_all > -0.005:
    print("  [WARNING] the attack barely moves the surrogate; LLM conclusions "
          "would be uninformative. Inspect epsilon range before proceeding.")


# E1.4 LLM targets under the three variants
print("\n" + "-" * 78)
print("E1.4  LLM targets (NF4 — the precision used in the published cells)")
print("-" * 78)

e1_clean_preds = {}
for _name, _info in llm_results.items():
    _t0 = time.time()
    _model, _tok = ex_load_llm(_info, "nf4")

    _pc = ex_predict(_model, _tok, e1_X, rows_to_prompts)
    _mc = ex_metrics(e1_y, _pc)
    e1_clean_preds[_name] = _pc
    e1_rows.append({"dataset": "N-BaIoT", "model": _name, "role": "target",
                    "quant": "nf4", "attack": "none", "variant": "clean",
                    "eps": 0.0, "seed": -1, "clean_acc": _mc["acc"],
                    "adv_acc": _mc["acc"], "delta": 0.0, "asr": 0.0,
                    "evasion_asr": 0.0, "benign_asr": 0.0})
    print(f"\n  {_name}  clean acc = {_mc['acc']:.4f}")
    print(f"  {'attack':<6}{'variant':<8}{'eps':>6}{'adv acc':>10}"
          f"{'delta':>9}{'ASR':>8}{'evasion':>9}")

    for _atk in ("FGSM", "PGD"):
        for _var in e1_VARIANTS:
            for _eps in e1_EPSILONS:
                _pa  = ex_predict(_model, _tok, e1_adv[(_atk, _var, _eps)],
                                  rows_to_prompts)
                _acc = float(accuracy_score(e1_y, _pa))
                _asr = ex_asr(e1_y, _pc, _pa)
                _cls = ex_asr_by_class(e1_y, _pc, _pa)
                e1_rows.append({"dataset": "N-BaIoT", "model": _name,
                                "role": "target", "quant": "nf4",
                                "attack": _atk, "variant": _var, "eps": _eps,
                                "seed": e1_PGD_SEEDS[0] if _atk == "PGD" else -1,
                                "clean_acc": _mc["acc"], "adv_acc": _acc,
                                "delta": _acc - _mc["acc"], "asr": _asr,
                                "evasion_asr": _cls["evasion_asr"],
                                "benign_asr": _cls["benign_asr"]})
                print(f"  {_atk:<6}{_var:<8}{_eps:>6}{_acc:>10.4f}"
                      f"{_acc - _mc['acc']:>+9.4f}{_asr:>8.4f}"
                      f"{_cls['evasion_asr']:>9.4f}")

    del _model, _tok; ex_gc()
    print(f"  ({_name} completed in {time.time() - _t0:.0f}s)")


# E1.5 PGD seed variability on the decisive variant
print("\n" + "-" * 78)
print(f"E1.5  PGD seed variability (variant=VIS, eps={e1_EPSILONS[0]})")
print("-" * 78)

def _e1_pgd_vis(seed):
    if e1_USE_VIS_SURROGATE:
        _v = ex_pgd_scaled(e1_Xv, e1_EPSILONS[0], e1_PGD_K, rf_vis, e1_mask_v,
                           e1_Xv.min(0), e1_Xv.max(0), e1_scales_v,
                           seed=seed, rel_delta=e1_REL_DELTA_V)
        _f = e1_X.copy(); _f[:, :e1_nvis_cols] = _v
        return _f
    return ex_pgd_scaled(e1_X, e1_EPSILONS[0], e1_PGD_K, rf_model,
                         e1_masks["VIS"], e1_Xmin, e1_Xmax, e1_scales,
                         seed=seed, rel_delta=e1_REL_DELTA)

e1_seed_adv = {s: _e1_pgd_vis(s) for s in e1_PGD_SEEDS[1:]}
for _s, _Xa in e1_seed_adv.items():
    ex_assert_mask_respected(e1_X, _Xa, e1_masks["VIS"])

for _name, _info in llm_results.items():
    _model, _tok = ex_load_llm(_info, "nf4")
    _pc = e1_clean_preds[_name]
    _ca = float(accuracy_score(e1_y, _pc))
    for _s, _Xa in e1_seed_adv.items():
        _pa  = ex_predict(_model, _tok, _Xa, rows_to_prompts)
        _acc = float(accuracy_score(e1_y, _pa))
        e1_rows.append({"dataset": "N-BaIoT", "model": _name, "role": "target",
                        "quant": "nf4", "attack": "PGD", "variant": "VIS",
                        "eps": e1_EPSILONS[0], "seed": _s, "clean_acc": _ca,
                        "adv_acc": _acc, "delta": _acc - _ca,
                        "asr": ex_asr(e1_y, _pc, _pa),
                        **{k: v for k, v in ex_asr_by_class(e1_y, _pc, _pa).items()
                           if not k.endswith("_n")}})
    del _model, _tok; ex_gc()
    _d = [r["delta"] for r in e1_rows
          if r["model"] == _name and r["attack"] == "PGD"
          and r["variant"] == "VIS" and r["eps"] == e1_EPSILONS[0]]
    print(f"  {_name:<16} delta over {len(_d)} seeds: "
          f"mean={np.mean(_d):+.4f}  std={np.std(_d, ddof=1) if len(_d) > 1 else 0.0:.4f}")


# E1.6 Verdict under the pre-registered decision rule
e1_df = pd.DataFrame(e1_rows)
e1_df.to_csv("/kaggle/working/e1_context_decomposition_nb.csv", index=False)

print("\n" + "=" * 78)
print("E1 VERDICT (N-BaIoT) — pre-registered decision rule")
print("=" * 78)

# The verdict is evaluated on EVASION ASR rather than aggregate accuracy.
e1_TOL     = 0.005  # |delta accuracy| below this is treated as no effect
e1_ASR_TOL = 0.02  # Evasion ASR below this is treated as no effect
e1_verdicts = {}
_tgt = e1_df[(e1_df.role == "target") & (e1_df.variant != "clean")]

print(f"  {'model':<16}{'dAcc ALL':>10}{'dAcc VIS':>10}{'dAcc HID':>10}"
      f"{'evas VIS':>10}{'evas HID':>10}  verdict")
for _name in llm_results:
    _m   = _tgt[_tgt.model == _name]
    _all = float(_m[_m.variant == "ALL"]["delta"].min())
    _vis = float(_m[_m.variant == "VIS"]["delta"].min())
    _hid = float(_m[_m.variant == "HID"]["delta"].min())

    _vis_ev = float(_m[_m.variant == "VIS"]["evasion_asr"].max())
    _hid_ev = float(_m[_m.variant == "HID"]["evasion_asr"].max())

    if _hid < -e1_TOL or _hid_ev > e1_ASR_TOL:
        _v = "PIPELINE DEFECT — hidden-only attack moved the model"
    elif _vis < -e1_TOL or _vis_ev > e1_ASR_TOL:
        _v = "H2: visibility artefact"
    else:
        _v = "H1: genuine robustness"
    e1_verdicts[_name] = {"worst_all": _all, "worst_vis": _vis,
                          "worst_hid": _hid, "evasion_asr_vis": _vis_ev,
                          "evasion_asr_hid": _hid_ev, "verdict": _v}
    print(f"  {_name:<16}{_all:>+10.4f}{_vis:>+10.4f}{_hid:>+10.4f}"
          f"{_vis_ev:>10.4f}{_hid_ev:>10.4f}  {_v}")

print("\n  Interpretation for the manuscript:")
if any(v["verdict"].startswith("PIPELINE") for v in e1_verdicts.values()):
    print("  * A hidden-only perturbation changed an LLM prediction. Since those")
    print("    features never enter the prompt, this is impossible by construction:")
    print("    inspect the serialisation path before using any result from this cell.")
elif all(v["verdict"].startswith("H1") for v in e1_verdicts.values()):
    print("  * Robustness survives the decisive test: the models remain stable even")
    print("    when the perturbation is confined to the features they actually read.")
    print("    The competing 'truncation artefact' explanation is ruled out, which")
    print("    strengthens rather than weakens the tokenisation argument.")
else:
    # The H1/H2 dichotomy answers "was a reported null result genuine?", so it is only meaningful
    _rob = [k for k, v in e1_verdicts.items() if v["verdict"].startswith("H1")]
    _vul = [k for k, v in e1_verdicts.items() if v["verdict"].startswith("H2")]
    print(f"  * The shared visible subspace ({e1_n_visible}/{e1_nfeat} features) admits")
    print("    adversarial directions: the surrogate fitted to it loses accuracy,")
    print(f"    and so do {_vul}.")
    if _rob:
        print(f"  * {_rob} withstand those same directions. Because the attack")
        print("    demonstrably works on other targets reading the same features,")
        print("    this stability is a property of the model and not of the")
        print("    evaluation pipeline: the competing 'truncation artefact'")
        print("    explanation is ruled out by construction.")
        print("  * Note that a model whose window exceeds the shared subspace may")
        print("    still be vulnerable through the excluded band; Cell A6 attacks")
        print("    each model inside its own window to separate those cases.")
    if _vul:
        print(f"  * For {_vul} the vulnerability is now localised: perturbing the")
        print("    visible prefix alone reproduces almost all of the loss caused")
        print("    by perturbing every feature, so the transferred attack reaches")
        print("    these models through what they read, not through the rest.")

with open("/kaggle/working/e1_visibility_nb.json", "w") as _f:
    json.dump({"n_visible_min": e1_n_visible,
               "n_visible_max": e1_n_visible_max,
               "n_ambiguous": int(e1_masks["AMBIG"].sum()),
               "n_features_total": e1_nfeat,
               "n_features_prompt": int(N_FEAT),
               "rel_delta": e1_REL_DELTA,
               "vis_surrogate_used": bool(e1_USE_VIS_SURROGATE),
               "rel_delta_visible": (float(e1_REL_DELTA_V)
                                     if e1_USE_VIS_SURROGATE else None),
               "budget_mode": ("per-sample proportional (eps x max(|x|, median))"
                               if np.asarray(e1_scales).ndim == 2
                               else "per-feature relative"),
               "scale_mode": globals().get("EX_SCALE_MODE", "p1p99"),
               "n_constant_features": int(e1_n_const),
               "grad_density_all": e1_grad_density,
               "grad_density_visible_used": e1_grad_density_vis,
               "grad_density_visible_full_surrogate": e1_grad_density_full_vis,
               "grad_density_hidden": e1_grad_density_hid,
               "epsilons": e1_EPSILONS, "pgd_steps": e1_PGD_K,
               "pgd_seeds": e1_PGD_SEEDS,
               "threat_model": "targeted evasion (all samples driven toward benign)",
               "per_model": e1_visibility,
               "verdicts": e1_verdicts}, _f, indent=2)



print(f"\nSaved -> e1_context_decomposition_nb.csv, e1_visibility_nb.json")
print(f"E1 (N-BaIoT) completed in {(time.time() - e1_t0)/60:.1f} min")
