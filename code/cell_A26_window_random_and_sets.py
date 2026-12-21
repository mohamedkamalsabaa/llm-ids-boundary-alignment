# Inside the window: is the attack adversarial, and is the failure set the same one
import numpy as np, pandas as pd, json, os, time, itertools
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A26 — RANDOM CONTROL AND FAILURE-SET IDENTITY, INSIDE THE WINDOW  "
      "[pre-registered]")
print("=" * 78)
a26_t0 = time.time()

A26_EPS   = globals().get("A25_EPS", globals().get("A13_EPS", 0.01))
A26_REL   = globals().get("A25_REL", globals().get("e1_REL_DELTA", 1e-5))
A26_SEEDS = globals().get("A25_SURROGATE_SEEDS", [11, 22, 33, 44, 55])
A26_STRICT, A26_LOOSE = 0.10, 0.50
A26_N_RANDOM = 3

assert "a21_models" in globals() and len(a21_models) == 2, (
    "A26 needs the two adapters A21 prepares; run A21 (and A25) first in "
    "this session.")
K = int(globals().get("A25_K_LLAMA", globals().get("A25_K", 10)))
print(f"\n  window: {K} features (the model's own, as measured in A25)")

a26_pred = {
    "status": "pre-registered, written before any measurement in this cell",
    "P1": ("inside the window, support-matched random perturbation yields "
           "evasion below one tenth of the guided rate on the vulnerable "
           "adapter"),
    "P2": "the flipped sets of the eight window-matched guided attacks are identical",
    "falsifiers": {"P1": f"ratio reaches {A26_STRICT:.0%} or more",
                   "P2": "any pair of flipped sets differs"},
    "note_on_P1": ("A21 registered this threshold in words as one tenth while "
                   "coding one half; the measured 0.387 fell between them. The "
                   "stricter value is used here and the looser is reported as a "
                   "landmark, not a criterion."),
    "full_space_reference": {"support_matched_random": [0.1072, 0.1082, 0.1162],
                             "guided": 0.3006},
    "window": K, "eps": A26_EPS,
}
with open("/kaggle/working/a26_prediction.json", "w") as _f:
    json.dump(a26_pred, _f, indent=2)
print("  prediction written before measurement")

# A26.1 Shared state
a26_X, a26_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a26_scales, _ = ex_feature_scales(a26_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a26_lo, a26_hi = a26_X.min(0), a26_X.max(0)
a26_mask = np.ones(K, dtype=bool)
a26_clean = {t: ex_predict(m, tk, a26_X, rows_to_prompts)
             for t, (m, tk) in a21_models.items()}
for _t, _p in a26_clean.items():
    print(f"  {_t:<11} clean acc = {accuracy_score(a26_y, _p):.4f}")


def a26_embed(Xw):
    """Write a perturbed prefix back into the full vector."""
    _X = a26_X.copy(); _X[:, :K] = Xw; return _X


def a26_apply(grad_w):
    """Apply the budget to the window and return the full-length matrix."""
    _Xw = ex_fgsm_scaled(a26_X[:, :K], grad_w, A26_EPS, a26_mask,
                         a26_lo[:K], a26_hi[:K], a26_scales[:, :K])
    return a26_embed(_Xw)


def a26_eval(X_adv, label, kind, surrogate_evasion=np.nan):
    row = {"attack": label, "kind": kind, "surrogate_evasion": surrogate_evasion}
    flips = {}
    for _t, (_m, _tk) in a21_models.items():
        _pa = ex_predict(_m, _tk, X_adv, rows_to_prompts)
        row[f"evasion_{_t}"] = ex_asr_by_class(a26_y, a26_clean[_t], _pa)["evasion_asr"]
        _f = np.flatnonzero(a26_clean[_t] != _pa)
        row[f"flips_{_t}"] = int(len(_f))
        flips[_t] = _f
    return row, flips


# A26.2 The eight guided attacks, with their flipped sets recorded
print("\n" + "-" * 78)
print("Guided attacks inside the window, recording which samples flip")
print("-" * 78)
a26_rows, a26_flips = [], {}
_surrogates = [(f"rf_seed{s}", RandomForestClassifier(n_estimators=100,
                                                      random_state=s, n_jobs=-1))
               for s in A26_SEEDS] + [
    ("ExtraTrees", ExtraTreesClassifier(n_estimators=100, random_state=0, n_jobs=-1)),
    ("HistGB",     HistGradientBoostingClassifier(random_state=0)),
    ("MLP",        make_pipeline(QuantileTransformer(output_distribution="normal",
                                                     random_state=0),
                                 MLPClassifier(hidden_layer_sizes=(128, 64),
                                               max_iter=1500, random_state=0))),
]
for _name, _sur in _surrogates:
    _sur.fit(X_train[:, :K], y_train)
    _g = ex_rf_grad_sign_scaled(a26_X[:, :K], _sur, a26_mask,
                                a26_scales[:, :K], A26_REL)
    _Xa = a26_apply(_g)
    _sev = ex_asr_by_class(a26_y, _sur.predict(a26_X[:, :K]),
                           _sur.predict(_Xa[:, :K]))["evasion_asr"]
    _row, _fl = a26_eval(_Xa, _name, "guided", _sev)
    a26_rows.append(_row); a26_flips[_name] = _fl
    print(f"  {_name:<12} surrogate {_sev:.4f} | "
          + " | ".join(f"{k} {_row[f'evasion_{k}']:.4f} "
                       f"({_row[f'flips_{k}']} flips)" for k in a26_clean))
    # The support of the last forest is reused for the support-matched control
    if _name == f"rf_seed{A26_SEEDS[0]}":
        a26_support = (_g != 0)

# A26.3 Random controls inside the window
print("\n" + "-" * 78)
print("Random controls inside the window")
print("-" * 78)
print(f"  the guided attack moves {a26_support.mean():.1%} of the window's")
print(f"  coordinates; the support-matched control moves exactly those.")
for _r in range(A26_N_RANDOM):
    _rng = np.random.RandomState(_r)
    for _kind in ("dense", "support"):
        _sign = _rng.choice([-1.0, 1.0], size=(len(a26_X), K)).astype(np.float32)
        if _kind == "support":
            _sign = _sign * a26_support
        _Xa = a26_apply(_sign)
        _row, _fl = a26_eval(_Xa, f"random_{_kind}_{_r}", f"random_{_kind}")
        a26_rows.append(_row); a26_flips[f"random_{_kind}_{_r}"] = _fl
        print(f"  random {_kind:<8}{_r}: "
              + " | ".join(f"{k} {_row[f'evasion_{k}']:.4f} "
                           f"({_row[f'flips_{k}']} flips)" for k in a26_clean))

a26_df = pd.DataFrame(a26_rows)
a26_df.to_csv("/kaggle/working/a26_window_random_and_sets.csv", index=False)
np.savez("/kaggle/working/a26_flip_sets.npz",
         **{f"{a}__{t}": f for a, d in a26_flips.items() for t, f in d.items()})

# A26.4 The pre-registered tests
print("\n" + "=" * 78)
print("A26 RESULT")
print("=" * 78)
_tags = [c[len("evasion_"):] for c in a26_df.columns if c.startswith("evasion_")]
_vul = "vulnerable" if "vulnerable" in _tags else _tags[-1]
_rob = "robust" if "robust" in _tags else _tags[0]

_guided = a26_df[a26_df.kind == "guided"][f"evasion_{_vul}"]
_supp = a26_df[a26_df.kind == "random_support"][f"evasion_{_vul}"]
_dense = a26_df[a26_df.kind == "random_dense"][f"evasion_{_vul}"]
_g_med = float(_guided.median())
_ratio = float(_supp.max()) / max(_g_med, 1e-12)
_p1 = _ratio < A26_STRICT
print(f"\n  P1  guided (median over 8 surrogates) = {_g_med:.4f}")
print(f"      support-matched random (max over {A26_N_RANDOM}) = "
      f"{float(_supp.max()):.4f}   ratio = {_ratio:.3f}")
print(f"      dense random (max) = {float(_dense.max()):.4f}")
print(f"      -> P1 {'CONFIRMED' if _p1 else 'FALSIFIED'} at the registered "
      f"threshold of {A26_STRICT:.0%}"
      f"  (landmark {A26_LOOSE:.0%}: "
      f"{'below' if _ratio < A26_LOOSE else 'above'})")

_gnames = [n for n, _ in _surrogates]
_pairs = list(itertools.combinations(_gnames, 2))
_same = all(np.array_equal(a26_flips[a][_vul], a26_flips[b][_vul]) for a, b in _pairs)
_jac = []
for a, b in _pairs:
    _A, _B = set(a26_flips[a][_vul].tolist()), set(a26_flips[b][_vul].tolist())
    _u = len(_A | _B)
    _jac.append(len(_A & _B) / _u if _u else float("nan"))
print(f"\n  P2  flipped sets of the {len(_gnames)} guided attacks identical: "
      f"{_same}  -> {'CONFIRMED' if _same else 'FALSIFIED'}")
if _jac:
    print(f"      pairwise Jaccard over {len(_pairs)} pairs: "
          f"min {min(_jac):.4f}, median {float(np.median(_jac)):.4f}")

# Overlap between the guided set and what random moves
_ref = set(a26_flips[_gnames[0]][_vul].tolist())
_rand_keys = [k for k in a26_flips if k.startswith("random_support")]
if _ref and _rand_keys:
    _ov = []
    for k in _rand_keys:
        _R = set(a26_flips[k][_vul].tolist())
        _ov.append(len(_ref & _R) / max(len(_R), 1))
    print(f"\n  Of the samples random perturbation moves, "
          f"{float(np.mean(_ov)):.1%} are inside the guided set on average.")

print("\n" + "=" * 78)
print("READING")
print("=" * 78)
if _p1 and _same:
    a26_verdict = ("adversarial and set-stable: the guided attack does what "
                   "random perturbation does not, and moves the same samples "
                   "under every surrogate")
    print(f"\n  {a26_verdict}.")
    print("  The phenomenon can be described as transferred attack success,")
    print("  and the adapter's failure set is a property of the adapter rather")
    print("  than of the surrogate that found it.")
elif _same and not _p1:
    a26_verdict = ("set-stable but not specifically adversarial: a fixed set of "
                   "samples moves under almost any perturbation of this size")
    print(f"\n  {a26_verdict}.")
    print(f"  Random perturbation of the same magnitude reaches {_ratio:.0%} of")
    print("  the guided rate, and every surrogate moves the same samples. The")
    print("  right description is a fragile region near the decision boundary,")
    print("  not transferred attack success; the same reading accounts for the")
    print("  quantisation result, where an 8-bit format moves samples of the")
    print("  same order across the boundary.")
elif _p1 and not _same:
    a26_verdict = ("adversarial but set-dependent: the rate is stable while the "
                   "samples are not")
    print(f"\n  {a26_verdict}.")
    print("  Eight surrogates agree on how many samples they move and disagree")
    print("  on which. Report the rate and state that the failure set is not")
    print("  a fixed property of the adapter.")
else:
    a26_verdict = "neither specifically adversarial nor set-stable"
    print(f"\n  {a26_verdict}.")
    print("  The measured rate is reproducible but neither the direction nor")
    print("  the identity of the moved samples is. Describe it as sensitivity")
    print("  to perturbation of this magnitude and nothing stronger.")

print(f"\n  The zero-evasion adapter across all {len(a26_df)} attacks in this "
      f"cell: max evasion {float(a26_df[f'evasion_{_rob}'].max()):.4f}, "
      f"max flips {int(a26_df[f'flips_{_rob}'].max())}.")

with open("/kaggle/working/a26_result.json", "w") as _f:
    json.dump({"prediction": a26_pred, "verdict": a26_verdict,
               "P1": bool(_p1), "P2": bool(_same), "ratio": _ratio,
               "guided_median": _g_med,
               "random_support_max": float(_supp.max()),
               "random_dense_max": float(_dense.max()),
               "pairwise_jaccard_min": float(min(_jac)) if _jac else None,
               "rows": a26_rows}, _f, indent=2, default=float)

print(f"\n  Saved -> a26_window_random_and_sets.csv / .json, "
      f"a26_flip_sets.npz")
print(f"A26 completed in {(time.time() - a26_t0)/60:.1f} min")
