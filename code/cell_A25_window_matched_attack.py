# The surrogate test, repeated inside the observation space
import numpy as np, pandas as pd, json, os, time
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer

print("=" * 78)
print("A25 — SURROGATE DEPENDENCE INSIDE THE OBSERVATION SPACE  "
      "[pre-registered]")
print("=" * 78)
a25_t0 = time.time()

A25_EPS = globals().get("A21_EPS", globals().get("A13_EPS", 0.01))
A25_REL = globals().get("e1_REL_DELTA", 1e-5)
A25_ROBUST_THRESHOLD = globals().get("A13_ROBUST_THRESHOLD", 0.02)
A25_SURROGATE_SEEDS = globals().get("A21_SURROGATE_SEEDS", [11, 22, 33, 44, 55])

assert "a21_models" in globals() and len(a21_models) == 2, (
    "A25 needs the two adapters A21 prepares. Run A21 first in this session; "
    "it leaves them loaded as `a21_models` precisely so that this cell does "
    "not retrain them, which would vary the adapter as well as the attack.")

# A25.1 The window, measured here
a25_vis = {}
for _n, _info in llm_results.items():
    _tok = AutoTokenizer.from_pretrained(_info["tok_path"], trust_remote_code=True)
    if _tok.pad_token is None: _tok.pad_token = _tok.eos_token
    a25_vis[_n] = ex_visibility_report(_tok, to_prompt,
                                       np.asarray(X_test, np.float32),
                                       feature_names, N_FEAT,
                                       n_probe=globals().get("EX_PROBE_N", 64))
    del _tok; ex_gc()
A25_K = int(min(r["visible_min"] for r in a25_vis.values()
                if r is not None))
_llama = [k for k in a25_vis if "LLaMA" in k]
A25_K_LLAMA = int(a25_vis[_llama[0]]["visible_min"]) if _llama else A25_K
print(f"\n  measured windows: "
      + ", ".join(f"{k} {v['visible_min']}" for k, v in a25_vis.items()))
print(f"  attacks are confined to the first {A25_K_LLAMA} features, the window "
      f"of the model under test")

a25_pred = {
    "status": "pre-registered, written before any measurement in this cell",
    "H_stable": ("the zero-evasion adapter stays below the robust threshold "
                 "under window-matched attacks from every surrogate"),
    "H_attack": ("the other adapter's evasion varies less across forest seeds "
                 "inside the window than it did in the full space"),
    "falsifier_H_stable": "any surrogate drives it above 0.02",
    "falsifier_H_attack": "the window-matched spread is not smaller than A21's",
    "held_fixed": ["adapters", "epsilon", "probe step", "budget definition"],
    "changed": "surrogate fitted and attack confined to the visible window",
    "window": A25_K_LLAMA, "eps": A25_EPS, "surrogate_seeds": A25_SURROGATE_SEEDS,
}
with open("/kaggle/working/a25_prediction.json", "w") as _f:
    json.dump(a25_pred, _f, indent=2)
print("  prediction written before measurement")

# A25.2 Shared state
a25_X, a25_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a25_scales, _ = ex_feature_scales(a25_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a25_lo, a25_hi = a25_X.min(0), a25_X.max(0)
K = A25_K_LLAMA
a25_clean = {t: ex_predict(m, tk, a25_X, rows_to_prompts)
             for t, (m, tk) in a21_models.items()}
for _t, _p in a25_clean.items():
    print(f"  {_t:<11} clean acc = {accuracy_score(a25_y, _p):.4f}")


def a25_attack(surrogate):
    """Window-matched adversarial set and the surrogate's own evasion."""
    _m = np.ones(K, dtype=bool)
    _g = ex_rf_grad_sign_scaled(a25_X[:, :K], surrogate, _m,
                                a25_scales[:, :K], A25_REL)
    _Xw = ex_fgsm_scaled(a25_X[:, :K], _g, A25_EPS, _m,
                         a25_lo[:K], a25_hi[:K], a25_scales[:, :K])
    _Xfull = a25_X.copy(); _Xfull[:, :K] = _Xw
    _sev = ex_asr_by_class(a25_y, surrogate.predict(a25_X[:, :K]),
                           surrogate.predict(_Xw))["evasion_asr"]
    return _Xfull, _sev


def a25_evaluate(X_adv):
    out = {}
    for _t, (_m, _tk) in a21_models.items():
        _pa = ex_predict(_m, _tk, X_adv, rows_to_prompts)
        out[_t] = ex_asr_by_class(a25_y, a25_clean[_t], _pa)["evasion_asr"]
    return out


# A25.3 Five forests, three families, inside the window
a25_rows = []
print("\n" + "-" * 78)
print(f"Window-matched surrogates (fitted and attacking on {K} features)")
print("-" * 78)
for _s in A25_SURROGATE_SEEDS:
    _sur = RandomForestClassifier(n_estimators=100, random_state=_s,
                                  n_jobs=-1).fit(X_train[:, :K], y_train)
    _Xa, _sev = a25_attack(_sur)
    _ev = a25_evaluate(_Xa)
    a25_rows.append(dict(kind="surrogate_seed", surrogate=f"rf_seed{_s}",
                         surrogate_evasion=_sev, **{f"evasion_{k}": v
                                                    for k, v in _ev.items()}))
    print(f"  RF({_s:>2}): surrogate {_sev:.4f} | "
          + " | ".join(f"{k} {v:.4f}" for k, v in _ev.items()))

for _name, _sur in (("ExtraTrees", ExtraTreesClassifier(n_estimators=100,
                                                        random_state=0, n_jobs=-1)),
                    ("HistGB", HistGradientBoostingClassifier(random_state=0)),
                    ("MLP", make_pipeline(QuantileTransformer(
                        output_distribution="normal", random_state=0),
                        MLPClassifier(hidden_layer_sizes=(128, 64),
                                      max_iter=1500, random_state=0)))):
    _sur.fit(X_train[:, :K], y_train)
    _Xa, _sev = a25_attack(_sur)
    _ev = a25_evaluate(_Xa)
    a25_rows.append(dict(kind="surrogate_family", surrogate=_name,
                         surrogate_evasion=_sev, **{f"evasion_{k}": v
                                                    for k, v in _ev.items()}))
    print(f"  {_name:<10}: surrogate {_sev:.4f} | "
          + " | ".join(f"{k} {v:.4f}" for k, v in _ev.items()))

a25_df = pd.DataFrame(a25_rows)
a25_df.to_csv("/kaggle/working/a25_window_matched_surrogates.csv", index=False)

# A25.4 The pre-registered tests
print("\n" + "=" * 78)
print("A25 RESULT")
print("=" * 78)
_tags = [c[len("evasion_"):] for c in a25_df.columns if c.startswith("evasion_")]
_rob_tag = "robust" if "robust" in _tags else _tags[0]
_vul_tag = "vulnerable" if "vulnerable" in _tags else _tags[-1]

_rob_max = float(a25_df[f"evasion_{_rob_tag}"].max())
_h_stable = _rob_max < A25_ROBUST_THRESHOLD
print(f"\n  H_stable  maximum evasion of the zero-evasion adapter across "
      f"{len(a25_df)} window-matched attacks = {_rob_max:.4f}"
      f"  -> {'SUPPORTED' if _h_stable else 'FALSIFIED'}")

_seeds_here = a25_df[a25_df.kind == "surrogate_seed"][f"evasion_{_vul_tag}"]
_spread_here = float(_seeds_here.max() - _seeds_here.min())
_spread_a21 = None
_a21_file = "/kaggle/working/a21_attack_validity.csv"
if os.path.exists(_a21_file):
    _a21 = pd.read_csv(_a21_file)
    _s21 = _a21[_a21.kind == "surrogate_seed"]["evasion_vulnerable"]
    _spread_a21 = float(_s21.max() - _s21.min())
print(f"\n  H_attack  spread of the other adapter across the five forest seeds:")
print(f"            window-matched {_spread_here:.4f}"
      + (f", full-space {_spread_a21:.4f}" if _spread_a21 is not None
         else ", full-space figure not found"))
_h_attack = (_spread_a21 is not None) and (_spread_here < _spread_a21)
print(f"            -> {'SUPPORTED' if _h_attack else 'FALSIFIED' if _spread_a21 is not None else 'NOT EVALUABLE'}")

_weak = a25_df[a25_df.surrogate_evasion < 0.05]
if len(_weak):
    print(f"\n  [caveat] {list(_weak.surrogate)} moved their own surrogate by "
          f"less than 0.05 inside the window, so a low target evasion there "
          f"reflects a weak attack rather than a resistant adapter.")

print("\n" + "=" * 78)
print("READING")
print("=" * 78)
if _h_stable and _h_attack:
    a25_verdict = ("the asymmetry survives inside the observation space, and "
                   "surrogate dependence is an artefact of attacking where the "
                   "model cannot see")
    print(f"\n  {a25_verdict}.")
    print("  A21's surrogate dependence was measured under the same")
    print("  observation-space mismatch this study identifies elsewhere. With")
    print("  every surrogate fitted to the features the model reads, the")
    print("  spread across surrogates narrows and the zero-evasion adapter")
    print("  remains unmoved. This is the version of the test to report.")
elif _h_stable:
    a25_verdict = ("the zero-evasion adapter is stable inside the window, but "
                   "surrogate dependence persists")
    print(f"\n  {a25_verdict}.")
    print("  Matching the observation space does not remove the dependence, so")
    print("  the attack's construction is part of the phenomenon rather than a")
    print("  measurement artefact. Report the spread under both protocols and")
    print("  describe the vulnerable outcome as attack-dependent.")
else:
    a25_verdict = "the zero-evasion adapter is not stable inside the window"
    print(f"\n  {a25_verdict}.")
    print(f"  Some window-matched surrogate drives it to {_rob_max:.4f}. Its")
    print("  apparent resistance in the full space was then a consequence of")
    print("  attacking features it does not read, and the asymmetry between the")
    print("  two adapters must be restated in those terms.")

with open("/kaggle/working/a25_result.json", "w") as _f:
    json.dump({"prediction": a25_pred, "verdict": a25_verdict,
               "H_stable": bool(_h_stable), "H_attack": bool(_h_attack),
               "window": K, "robust_max": _rob_max,
               "spread_window_matched": _spread_here,
               "spread_full_space": _spread_a21,
               "rows": a25_rows}, _f, indent=2, default=float)

print(f"\n  Saved -> a25_window_matched_surrogates.csv / .json")
print(f"A25 completed in {(time.time() - a25_t0)/60:.1f} min")
