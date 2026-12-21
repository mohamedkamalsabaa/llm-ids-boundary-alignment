# Is the two-valued outcome a property of the adapters or of one adversarial set?
import numpy as np, pandas as pd, torch, os, json, time
from torch.utils.data import Dataset as _DS21
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A21 — ATTACK VALIDITY AND SURROGATE DEPENDENCE  [pre-registered]")
print("=" * 78)
a21_t0 = time.time()

A21_MODEL = globals().get("A13_MODEL", "LLaMA-3.2-1B")
A21_EPS   = globals().get("A13_EPS", 0.01)
A21_SURROGATE_SEEDS = [11, 22, 33, 44, 55]
A21_GAP_THRESHOLD   = 0.10
# P1's threshold.
A21_RANDOM_RATIO       = 0.10  # P1 falsifier: random >= one tenth of guided
A21_RANDOM_RATIO_LOOSE = 0.50  # Reported alongside, not a criterion
A21_ROBUST_THRESHOLD = globals().get("A13_ROBUST_THRESHOLD", 0.02)

# Seeds for the two modes are taken from the sweep, not chosen here
_src = (a13_df if "a13_df" in globals()
        else pd.read_csv("/kaggle/working/a13_seed_distribution.csv"))
A21_SEED_ROBUST     = int(_src[_src.robust].sort_values("seed")["seed"].iloc[0])
A21_SEED_VULNERABLE = int(_src[~_src.robust].sort_values("seed")["seed"].iloc[0])

a21_pred = {
    "status": "pre-registered, written before any measurement in this cell",
    "P1": ("random-direction perturbation of equal per-entry magnitude yields "
           "evasion below one tenth of the surrogate-guided rate"),
    "P2": ("under all five surrogate seeds, evasion(vulnerable) exceeds "
           f"evasion(robust) by at least {A21_GAP_THRESHOLD}"),
    "P3": "the same ordering holds for every surrogate family tested",
    "falsifiers": {
        "P1": f"random reaches {A21_RANDOM_RATIO:.0%} or more of the guided rate "
              f"(the threshold stated in words; a looser {A21_RANDOM_RATIO_LOOSE:.0%} "
              f"is reported as a landmark but is not the criterion)",
        "P2": "any seed with gap below the threshold, or reversed",
        "P3": "any family with gap below the threshold, or reversed"},
    "status_P3": "exploratory in scope: a different family changes the attack too",
    "model": A21_MODEL, "eps": A21_EPS,
    "seed_robust": A21_SEED_ROBUST, "seed_vulnerable": A21_SEED_VULNERABLE,
    "surrogate_seeds": A21_SURROGATE_SEEDS,
}
with open("/kaggle/working/a21_prediction.json", "w") as _f:
    json.dump(a21_pred, _f, indent=2)
print(f"\n  prediction written before measurement")
print(f"  adapters: robust seed {A21_SEED_ROBUST}, vulnerable seed "
      f"{A21_SEED_VULNERABLE}  (taken from the sweep, not selected here)")

# A21.1 The two adapters
a21_X, a21_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a21_scales, _ = ex_feature_scales(a21_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a21_mask = np.ones(a21_X.shape[1], dtype=bool)
a21_rel = globals().get("e1_REL_DELTA", 1e-5)


class A21Dataset(_DS21):
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


def a21_train(seed):
    """Train one adapter, or load it if a previous cell saved it."""
    _saved = f"/kaggle/working/a17_adapter_seed{seed}"
    _info = llm_results[A21_MODEL]
    tok = AutoTokenizer.from_pretrained(_info["tok_path"], trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        _info["path"], num_labels=2,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True),
        device_map={"": DEVICE_ID}, ignore_mismatched_sizes=True,
        trust_remote_code=True)
    base.config.pad_token_id = tok.pad_token_id
    if os.path.isfile(os.path.join(_saved, "adapter_config.json")):
        from peft import PeftModel
        print(f"    reusing saved adapter for seed {seed}")
        return PeftModel.from_pretrained(base, _saved).eval(), tok
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
    base = prepare_model_for_kbit_training(base)
    m = get_peft_model(base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        modules_to_save=["score"], lora_dropout=0.05, bias="none"))
    Trainer(model=m, args=TrainingArguments(
        output_dir=f"/kaggle/working/a21_tmp_{seed}",
        num_train_epochs=3, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, learning_rate=2e-4, weight_decay=0.01,
        fp16=True, eval_strategy="no", save_strategy="no", logging_steps=400,
        report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
        warmup_steps=17, seed=seed, data_seed=seed, disable_tqdm=True),
        train_dataset=A21Dataset(X_train, y_train, tok)).train()
    m.eval()
    m.save_pretrained(f"/kaggle/working/a21_adapter_seed{seed}")
    return m, tok


print("\n  preparing the two adapters ...")
a21_models = {}
for _tag, _seed in (("robust", A21_SEED_ROBUST),
                    ("vulnerable", A21_SEED_VULNERABLE)):
    _t = time.time()
    a21_models[_tag] = a21_train(_seed)
    print(f"    {_tag:<11} seed {_seed}  ({(time.time()-_t)/60:.1f} min)")

# Clean predictions, computed once
a21_clean = {}
for _tag, (_m, _tk) in a21_models.items():
    a21_clean[_tag] = ex_predict(_m, _tk, a21_X, rows_to_prompts)
    print(f"    {_tag:<11} clean acc = "
          f"{accuracy_score(a21_y, a21_clean[_tag]):.4f}")

# The labels "robust" and "vulnerable" come from a sweep run in an earlier session, and two
_ref_grad = ex_rf_grad_sign_scaled(a21_X, rf_model, a21_mask, a21_scales, a21_rel)
_ref_adv = ex_fgsm_scaled(a21_X, _ref_grad, A21_EPS, a21_mask,
                          a21_X.min(0), a21_X.max(0), a21_scales)
a21_label_check = {}
for _tag, (_m, _tk) in a21_models.items():
    _pa = ex_predict(_m, _tk, _ref_adv, rows_to_prompts)
    _ev = ex_asr_by_class(a21_y, a21_clean[_tag], _pa)["evasion_asr"]
    _expected = _ev < A21_ROBUST_THRESHOLD if _tag == "robust" else _ev >= A21_ROBUST_THRESHOLD
    a21_label_check[_tag] = {"evasion": _ev, "matches_label": bool(_expected)}
    print(f"    {_tag:<11} evasion under the reference attack = {_ev:.6f}  "
          f"{'matches its label' if _expected else 'DOES NOT MATCH ITS LABEL'}")
assert all(v["matches_label"] for v in a21_label_check.values()), (
    "A seed did not reproduce the outcome recorded in the sweep, so the "
    "adapters here are not the ones the labels describe. That is itself a "
    "finding — record it — but the surrogate comparison below cannot be run "
    "against mislabelled adapters.")


def a21_evaluate(X_adv, label):
    """Evasion rate of both adapters and of the generating surrogate."""
    out = {"attack": label}
    for _tag, (_m, _tk) in a21_models.items():
        _pa = ex_predict(_m, _tk, X_adv, rows_to_prompts)
        _cls = ex_asr_by_class(a21_y, a21_clean[_tag], _pa)
        out[f"evasion_{_tag}"] = _cls["evasion_asr"]
        out[f"flips_{_tag}"] = int((a21_clean[_tag] != _pa).sum())
    return out


# A21.2 C1: random-direction baseline
print("\n" + "-" * 78)
print("C1  Random-direction baseline")
print("-" * 78)
print("  Same per-entry budget, random signs. If this moves the models as much")
print("  as the guided attack does, the guided attack is not what is being")
print("  measured.")

a21_rows = []
_grad_rf = ex_rf_grad_sign_scaled(a21_X, rf_model, a21_mask, a21_scales, a21_rel)
_X_guided = ex_fgsm_scaled(a21_X, _grad_rf, A21_EPS, a21_mask,
                           a21_X.min(0), a21_X.max(0), a21_scales)
_sev_guided = ex_asr_by_class(a21_y, rf_model.predict(a21_X),
                              rf_model.predict(_X_guided))["evasion_asr"]
_r = a21_evaluate(_X_guided, "guided (reference surrogate)")
_r.update({"kind": "guided", "surrogate": "rf_seed42",
           "surrogate_evasion": _sev_guided})
a21_rows.append(_r)
print(f"  guided : surrogate {_sev_guided:.4f} | "
      f"robust {_r['evasion_robust']:.4f} | vulnerable {_r['evasion_vulnerable']:.4f}")

# Two random controls, because they answer different questions.
_support = (_grad_rf != 0)
print(f"  guided attack moves {_support.mean():.1%} of coordinates; the")
print(f"  support-matched control moves exactly the same ones.")
for _s in (0, 1, 2):
    _rng = np.random.RandomState(_s)
    for _kind in ("dense", "support"):
        _sign = _rng.choice([-1.0, 1.0], size=a21_X.shape).astype(np.float32)
        if _kind == "support":
            _sign = _sign * _support
        _X_rand = ex_fgsm_scaled(a21_X, _sign, A21_EPS, a21_mask,
                                 a21_X.min(0), a21_X.max(0), a21_scales)
        _sev = ex_asr_by_class(a21_y, rf_model.predict(a21_X),
                               rf_model.predict(_X_rand))["evasion_asr"]
        _r = a21_evaluate(_X_rand, f"random {_kind} (seed {_s})")
        _r.update({"kind": f"random_{_kind}", "surrogate": f"rand_{_kind}_{_s}",
                   "surrogate_evasion": _sev})
        a21_rows.append(_r)
        print(f"  random {_kind:<8} {_s}: surrogate {_sev:.4f} | "
              f"robust {_r['evasion_robust']:.4f} | "
              f"vulnerable {_r['evasion_vulnerable']:.4f}")

# A21.3 C2: five surrogate seeds
print("\n" + "-" * 78)
print("C2  Five forests differing only in random_state")
print("-" * 78)
for _s in A21_SURROGATE_SEEDS:
    _sur = RandomForestClassifier(n_estimators=100, random_state=_s,
                                  n_jobs=-1).fit(X_train, y_train)
    _g = ex_rf_grad_sign_scaled(a21_X, _sur, a21_mask, a21_scales, a21_rel)
    _Xa = ex_fgsm_scaled(a21_X, _g, A21_EPS, a21_mask,
                         a21_X.min(0), a21_X.max(0), a21_scales)
    _sev = ex_asr_by_class(a21_y, _sur.predict(a21_X),
                           _sur.predict(_Xa))["evasion_asr"]
    _r = a21_evaluate(_Xa, f"RF seed {_s}")
    _r.update({"kind": "surrogate_seed", "surrogate": f"rf_seed{_s}",
               "surrogate_evasion": _sev})
    a21_rows.append(_r)
    print(f"  RF({_s:>2}): surrogate {_sev:.4f} | "
          f"robust {_r['evasion_robust']:.4f} | "
          f"vulnerable {_r['evasion_vulnerable']:.4f} | "
          f"gap {_r['evasion_vulnerable'] - _r['evasion_robust']:+.4f}")

# A21.4 C3: other surrogate families
print("\n" + "-" * 78)
print("C3  Other surrogate families  [exploratory in scope]")
print("-" * 78)
_families = {
    "ExtraTrees": ExtraTreesClassifier(n_estimators=100, random_state=0, n_jobs=-1),
    "HistGB":     HistGradientBoostingClassifier(random_state=0),
    "MLP":        make_pipeline(QuantileTransformer(output_distribution="normal",
                                                    random_state=0),
                                MLPClassifier(hidden_layer_sizes=(128, 64),
                                              max_iter=1500, random_state=0)),
}
for _name, _sur in _families.items():
    _sur.fit(X_train, y_train)
    _g = ex_rf_grad_sign_scaled(a21_X, _sur, a21_mask, a21_scales, a21_rel)
    _Xa = ex_fgsm_scaled(a21_X, _g, A21_EPS, a21_mask,
                         a21_X.min(0), a21_X.max(0), a21_scales)
    _sev = ex_asr_by_class(a21_y, _sur.predict(a21_X),
                           _sur.predict(_Xa))["evasion_asr"]
    _r = a21_evaluate(_Xa, _name)
    _r.update({"kind": "surrogate_family", "surrogate": _name,
               "surrogate_evasion": _sev})
    a21_rows.append(_r)
    print(f"  {_name:<10}: surrogate {_sev:.4f} | "
          f"robust {_r['evasion_robust']:.4f} | "
          f"vulnerable {_r['evasion_vulnerable']:.4f} | "
          f"gap {_r['evasion_vulnerable'] - _r['evasion_robust']:+.4f}")

# The two adapters are left loaded under `a21_models`, and also under
a24_adapters = a21_models
print("\n  the two adapters remain loaded as `a21_models` / `a24_adapters` "
      "for cell A24")

a21_df = pd.DataFrame(a21_rows)
a21_df["gap"] = a21_df["evasion_vulnerable"] - a21_df["evasion_robust"]
a21_df.to_csv("/kaggle/working/a21_attack_validity.csv", index=False)

# A21.5 The pre-registered tests
print("\n" + "=" * 78)
print("A21 RESULT")
print("=" * 78)
_guided = a21_df[a21_df.kind == "guided"].iloc[0]
_rand = a21_df[a21_df.kind == "random_support"]
_rand_dense = a21_df[a21_df.kind == "random_dense"]
_seeds = a21_df[a21_df.kind == "surrogate_seed"]
_fams = a21_df[a21_df.kind == "surrogate_family"]

_ratio = (float(_rand.evasion_vulnerable.max()) /
          max(float(_guided.evasion_vulnerable), 1e-12))
_p1 = _ratio < A21_RANDOM_RATIO
_p1_loose = _ratio < A21_RANDOM_RATIO_LOOSE
print(f"\n  P1  support-matched random / guided evasion on the vulnerable "
      f"adapter = {_ratio:.3f}  -> {'CONFIRMED' if _p1 else 'FALSIFIED'}")
print(f"      (dense random reaches "
      f"{float(_rand_dense.evasion_vulnerable.max()):.4f}; it moves every "
      f"coordinate, so it is the generous control)")
print(f"      against the looser {A21_RANDOM_RATIO_LOOSE:.0%} landmark: "
      f"{'below' if _p1_loose else 'above'}")
if _p1_loose and not _p1:
    print("      The guided attack is stronger than a support-matched random")
    print("      perturbation of the same magnitude, but not by the margin the")
    print("      hypothesis stated. Report this as falsified at the registered")
    print("      threshold and give the ratio, rather than adopting the looser")
    print("      value after seeing it.")
if not _p1:
    print("      A random perturbation of the same magnitude moves the model")
    print("      about as much as the guided one. The measurement is then")
    print("      sensitivity to perturbations of this size, not transferred")
    print("      attack success, and every evasion figure in the study must be")
    print("      re-described accordingly.")

_p2 = bool((_seeds.gap >= A21_GAP_THRESHOLD).all()) if len(_seeds) else False
print(f"\n  P2  gap across {len(_seeds)} surrogate seeds: "
      f"min {_seeds.gap.min():+.4f}, max {_seeds.gap.max():+.4f}  -> "
      f"{'CONFIRMED' if _p2 else 'FALSIFIED'}")
if _p2:
    print("      The ordering of the two adapters does not depend on which")
    print("      forest generated the attack, so it is a property of the")
    print("      adapters rather than of one adversarial set.")
else:
    print("      The ordering does not survive regenerating the attack. The")
    print("      two-valued outcome is then a property of the adversarial set")
    print("      used, and the central claim must be restated as such.")

_p3 = bool((_fams.gap >= A21_GAP_THRESHOLD).all()) if len(_fams) else False
print(f"\n  P3  gap across {len(_fams)} surrogate families: "
      f"min {_fams.gap.min():+.4f}, max {_fams.gap.max():+.4f}  -> "
      f"{'CONFIRMED' if _p3 else 'FALSIFIED'}  [exploratory in scope]")
_weak = _fams[_fams.surrogate_evasion < 0.05]
if len(_weak):
    print(f"      [caveat] {list(_weak.surrogate)} moved their own surrogate by")
    print("      less than 0.05, so a small gap there reflects a weak attack")
    print("      rather than a robust adapter.")

_ordering = bool((a21_df.gap >= 0).all())
a21_verdict = ("ordering preserved without reversal; fixed positive gap not preserved"
               if _ordering and not (_p2 and _p3) else
               "inspect ordering and registered gap separately")
print(f"\n  verdict: {a21_verdict}")

with open("/kaggle/working/a21_result.json", "w") as _f:
    json.dump({"prediction": a21_pred, "P1": bool(_p1), "P2": bool(_p2),
               "P3": bool(_p3), "random_ratio": _ratio,
               "verdict": a21_verdict, "rows": a21_rows}, _f, indent=2,
              default=float)

print(f"\n  Saved -> a21_attack_validity.csv / .json")
print(f"A21 completed in {(time.time() - a21_t0)/60:.1f} min")
