# Per-model visible-space attack (CICIoT2023)
import numpy as np, pandas as pd, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A6c — PER-MODEL VISIBLE-SPACE ATTACK (CICIoT2023)")
print("=" * 78)

a6c_t0 = time.time()
a6c_X_tr, a6c_y_tr = np.asarray(X_c_train, dtype=np.float32), np.asarray(y_c_train)
a6c_X_te, a6c_y_te = np.asarray(X_c_test,  dtype=np.float32), np.asarray(y_c_test)
a6c_mode  = globals().get("EX_SCALE_MODE", "prop")
a6c_EPS   = globals().get("e1c_EPSILONS", [0.01, 0.05, 0.10])
a6c_PGD_K = globals().get("e1c_PGD_K", 20)

# Per-model context windows, reused from E1 so the two cells describe the same partition
_a6c_src = (e1c_visibility if "e1c_visibility" in globals()
            else a5c_vis if "a5c_vis" in globals() else None)
assert _a6c_src is not None, \
    "run Cell A5c (or Cell C) first so the per-model context windows are known"
a6c_windows = {m: int(r["visible_min"]) for m, r in _a6c_src.items()}
print(f"\n  context windows: {a6c_windows}")

a6c_rows = []
for _name, _info in llm_results_cic.items():
    _k = a6c_windows[_name]
    print("\n" + "-" * 78)
    print(f"{_name}  —  own visible space = features[0:{_k}]")
    print("-" * 78)

    # Surrogate fitted to this model's window
    _rf_k = RandomForestClassifier(n_estimators=100, random_state=42,
                                   n_jobs=-1).fit(a6c_X_tr[:, :_k], a6c_y_tr)
    _Xk       = a6c_X_te[:, :_k]
    _scales_k, _ = ex_feature_scales(_Xk, mode=a6c_mode)
    _mask_k   = np.ones(_k, dtype=bool)
    _kmin, _kmax = _Xk.min(0), _Xk.max(0)

    # Probe step calibrated inside this window
    _sweep = ex_probe_report(_Xk, _rf_k, _mask_k, _scales_k,
                             rel_deltas=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
                             n_sample=200, seed=0)
    _ok    = [p for p in _sweep if p["density_masked"] >= 0.05]
    _delta = float(_ok[0]["rel_delta"]) if _ok else float(_sweep[-1]["rel_delta"])
    _grad  = ex_rf_grad_sign_scaled(_Xk, _rf_k, _mask_k, _scales_k, _delta)
    _pc_s  = _rf_k.predict(_Xk)
    _acc_s = float(accuracy_score(a6c_y_te, _pc_s))
    print(f"  surrogate on {_k} features: clean acc={_acc_s:.4f}  "
          f"probe={_delta:.0e}  gradient density={(_grad != 0).mean():.3f}")

    # Adversarial sets confined to this window
    _sets = {}
    for _eps in a6c_EPS:
        _adv_k = ex_fgsm_scaled(_Xk, _grad, _eps, _mask_k, _kmin, _kmax, _scales_k)
        _full  = a6c_X_te.copy(); _full[:, :_k] = _adv_k
        _sets[("FGSM", _eps)] = (_adv_k, _full)
    for _eps in a6c_EPS:
        _adv_k = ex_pgd_scaled(_Xk, _eps, a6c_PGD_K, _rf_k, _mask_k,
                               _kmin, _kmax, _scales_k, seed=0, rel_delta=_delta)
        _full  = a6c_X_te.copy(); _full[:, :_k] = _adv_k
        _sets[("PGD", _eps)] = (_adv_k, _full)
    for (_atk, _eps), (_adv_k, _full) in _sets.items():
        assert np.abs(_full[:, _k:] - a6c_X_te[:, _k:]).max() == 0, \
            "the attack modified a feature outside this model's window"

    # The model itself
    _model, _tok = ex_load_llm(_info, "nf4")
    _pc = ex_predict(_model, _tok, a6c_X_te, rows_to_prompts_cic)
    _ca = float(accuracy_score(a6c_y_te, _pc))
    print(f"  {_name} clean acc={_ca:.4f}")
    print(f"\n  {'attack':<6}{'eps':>6}{'surr acc':>10}{'surr evade':>12}"
          f"{'model acc':>11}{'delta':>9}{'model evade':>13}")

    for (_atk, _eps), (_adv_k, _full) in sorted(_sets.items()):
        _ps  = _rf_k.predict(_adv_k)
        _es  = ex_asr_by_class(a6c_y_te, _pc_s, _ps)["evasion_asr"]
        _pa  = ex_predict(_model, _tok, _full, rows_to_prompts_cic)
        _am  = float(accuracy_score(a6c_y_te, _pa))
        _em  = ex_asr_by_class(a6c_y_te, _pc, _pa)["evasion_asr"]
        a6c_rows.append({"model": _name, "window": _k, "attack": _atk, "eps": _eps,
                        "probe": _delta,
                        "surrogate_clean": _acc_s,
                        "surrogate_adv": float(accuracy_score(a6c_y_te, _ps)),
                        "surrogate_evasion": _es,
                        "model_clean": _ca, "model_adv": _am,
                        "model_delta": _am - _ca, "model_evasion": _em})
        print(f"  {_atk:<6}{_eps:>6}{float(accuracy_score(a6c_y_te, _ps)):>10.4f}"
              f"{_es:>12.4f}{_am:>11.4f}{_am - _ca:>+9.4f}{_em:>13.4f}")

    del _model, _tok; ex_gc()

a6c_df = pd.DataFrame(a6c_rows)
a6c_df.to_csv("/kaggle/working/a6c_per_model_visible_attack_cic.csv", index=False)

# Verdict
print("\n" + "=" * 78)
print("A6 VERDICT — each model attacked in its own observation space")
print("=" * 78)
print(f"\n  {'model':<16}{'window':>8}{'surr evade':>13}{'model evade':>14}"
      f"   reading")
a6c_verdicts = {}
for _name, _g in a6c_df.groupby("model"):
    _se = float(_g["surrogate_evasion"].max())
    _me = float(_g["model_evasion"].max())
    if _se < 0.02:
        _v = "inconclusive (surrogate not attackable)"
    elif _me < 0.02:
        _v = "robust in its own space"
    else:
        _v = "vulnerable in its own space"
    a6c_verdicts[_name] = {"window": int(_g["window"].iloc[0]),
                          "surrogate_evasion": _se, "model_evasion": _me,
                          "verdict": _v}
    print(f"  {_name:<16}{int(_g['window'].iloc[0]):>8}{_se:>13.4f}{_me:>14.4f}"
          f"   {_v}")

print("\n  For the manuscript:")
_rob = [k for k, v in a6c_verdicts.items() if v["verdict"].startswith("robust")]
_vul = [k for k, v in a6c_verdicts.items() if v["verdict"].startswith("vulnerable")]
if _rob:
    print(f"  * {_rob} withstand an attack that breaks a classifier trained on")
    print("    exactly the features they read. Stability there cannot be")
    print("    attributed to the perturbation missing their input.")
if _vul:
    print(f"  * {_vul} lose accuracy under the same construction, so the two")
    print("    groups differ in how the serialised numbers are represented")
    print("    rather than in what they observe.")
if _rob and _vul:
    print("  * The two groups observe overlapping feature sets and are attacked")
    print("    by the same procedure, which isolates the representation as the")
    print("    remaining difference between them.")

with open("/kaggle/working/a6c_per_model_visible_attack_cic.json", "w") as _f:
    json.dump({"windows": a6c_windows, "scale_mode": a6c_mode,
               "epsilons": a6c_EPS, "verdicts": a6c_verdicts}, _f, indent=2)
print(f"\n  Saved -> a6c_per_model_visible_attack_cic.csv / .json")
print(f"A6 completed in {(time.time() - a6c_t0)/60:.1f} min")
