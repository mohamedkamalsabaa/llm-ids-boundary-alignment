# Confirmatory test: does the decision margin separate the modes?
import numpy as np, pandas as pd, torch, gc, os, json, time, itertools, math
from torch.utils.data import Dataset as _DS15, TensorDataset, DataLoader as _DL15
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.metrics import accuracy_score
from scipy import stats as _st15

print("=" * 78)
print("A15 — MARGIN AS A PREDICTOR OF THE ROBUSTNESS MODE  [pre-registered]")
print("=" * 78)
a15_t0 = time.time()

A15_MODEL = globals().get("A13_MODEL", "LLaMA-3.2-1B")
A15_SEEDS = globals().get("A13_SEEDS",
                          [42, 2024, 31337, 7, 123, 555, 999, 1337, 20250, 88])
A15_EPS   = globals().get("A13_EPS", 0.01)
A15_ROBUST_THRESHOLD = globals().get("A13_ROBUST_THRESHOLD", 0.02)

# A15.0 Record the prediction before anything is trained
a15_pred = {
    "status": "pre-registered, written before any training in this cell",
    "hypothesis": ("mean decision margin on clean test inputs separates robust "
                   "from vulnerable adapters, robust larger"),
    "primary_statistic": "complete separation: min(robust margins) > max(vulnerable margins)",
    "secondary": ["Mann-Whitney U on group means", "rank-biserial effect size"],
    "falsifier": ("any overlap between the groups' margin ranges, regardless of "
                  "the size of the mean difference"),
    "margin_definitions_recorded": ["mean over all test samples (PRIMARY)",
                                    "median over all test samples (secondary)",
                                    "mean over samples the surrogate flips (secondary)"],
    "model": A15_MODEL, "seeds": A15_SEEDS, "eps": A15_EPS,
    "robust_threshold": A15_ROBUST_THRESHOLD,
    "motivating_observation": {"robust_seed_555_mean_margin": 17.406,
                               "vulnerable_seed_7_mean_margin": 15.706,
                               "source": "A14, one adapter per group"},
}
with open("/kaggle/working/a15_prediction.json", "w") as _f:
    json.dump(a15_pred, _f, indent=2)
print("\n  prediction written to a15_prediction.json before training begins")
print(f"  primary test: {a15_pred['primary_statistic']}")
print(f"  falsifier   : {a15_pred['falsifier']}")

# A15.1 Fixed attack, identical to A13
a15_X, a15_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a15_scales, _ = ex_feature_scales(a15_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a15_mask = np.ones(a15_X.shape[1], dtype=bool)
a15_grad = ex_rf_grad_sign_scaled(a15_X, rf_model, a15_mask, a15_scales,
                                  globals().get("e1_REL_DELTA", 1e-2))
a15_X_adv = ex_fgsm_scaled(a15_X, a15_grad, A15_EPS, a15_mask,
                           a15_X.min(0), a15_X.max(0), a15_scales)
a15_rf_flip = rf_model.predict(a15_X) != rf_model.predict(a15_X_adv)
print(f"  attack fixed; the surrogate flips {int(a15_rf_flip.sum())} samples")


class A15Dataset(_DS15):
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


def a15_logits(model, tok, X):
    enc = tok(rows_to_prompts(X), truncation=True, max_length=EX_MAX_LEN,
              padding="max_length", return_tensors="pt")
    out = []
    with torch.no_grad():
        for ids, msk in _DL15(TensorDataset(enc["input_ids"], enc["attention_mask"]),
                              batch_size=EX_BATCH_SIZE):
            out.append(model(input_ids=ids.to(DEVICE),
                             attention_mask=msk.to(DEVICE)).logits.float().cpu())
    return torch.cat(out).numpy()


# A15.2 Sweep
a15_rows = []
for _i, _seed in enumerate(A15_SEEDS, 1):
    _t = time.time()
    print("\n" + "-" * 78)
    print(f"[{_i}/{len(A15_SEEDS)}]  seed {_seed}")
    print("-" * 78)
    torch.manual_seed(_seed); torch.cuda.manual_seed_all(_seed); np.random.seed(_seed)
    _info = llm_results[A15_MODEL]
    _tok = AutoTokenizer.from_pretrained(_info["tok_path"], trust_remote_code=True)
    if _tok.pad_token is None: _tok.pad_token = _tok.eos_token
    _base = AutoModelForSequenceClassification.from_pretrained(
        _info["path"], num_labels=2,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True),
        device_map={"": DEVICE_ID}, ignore_mismatched_sizes=True,
        trust_remote_code=True)
    _base.config.pad_token_id = _tok.pad_token_id
    _base = prepare_model_for_kbit_training(_base)
    _m = get_peft_model(_base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        modules_to_save=["score"], lora_dropout=0.05, bias="none"))
    Trainer(model=_m, args=TrainingArguments(
        output_dir=f"/kaggle/working/a15_tmp_{_seed}",
        num_train_epochs=3, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, learning_rate=2e-4, weight_decay=0.01,
        fp16=True, eval_strategy="no", save_strategy="no", logging_steps=200,
        report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
        warmup_steps=17, seed=_seed, data_seed=_seed, disable_tqdm=True),
        train_dataset=A15Dataset(X_train, y_train, _tok)).train()
    _m.eval()

    _lc = a15_logits(_m, _tok, a15_X)
    _la = a15_logits(_m, _tok, a15_X_adv)
    del _m, _base, _tok; ex_gc()

    _pc, _pa = _lc.argmax(1), _la.argmax(1)
    _margin  = np.abs(_lc[:, 1] - _lc[:, 0])
    _ev = ex_asr_by_class(a15_y, _pc, _pa)["evasion_asr"]
    a15_rows.append({
        "seed": _seed, "clean_acc": float(accuracy_score(a15_y, _pc)),
        "evasion": _ev, "robust": bool(_ev < A15_ROBUST_THRESHOLD),
        "margin_mean": float(_margin.mean()),  # PRIMARY
        "margin_median": float(np.median(_margin)),  # Secondary
        "margin_on_rf_flips": float(_margin[a15_rf_flip].mean()),  # Secondary
        "margin_std": float(_margin.std()),
        "minutes": (time.time() - _t) / 60})
    print(f"  clean acc={a15_rows[-1]['clean_acc']:.4f}  evasion={_ev:.4f}  "
          f"{'ROBUST' if a15_rows[-1]['robust'] else 'vulnerable'}  "
          f"margin mean={_margin.mean():.3f}  ({(time.time()-_t)/60:.1f} min)")

a15_df = pd.DataFrame(a15_rows)
a15_df.to_csv("/kaggle/working/a15_margin_test.csv", index=False)

# A15.3 The pre-registered test
print("\n" + "=" * 78)
print("A15 RESULT")
print("=" * 78)
print(f"\n  {'seed':>7}{'evasion':>10}{'outcome':>13}{'margin mean':>14}"
      f"{'median':>10}{'on flips':>11}")
for _, _r in a15_df.sort_values(["robust", "margin_mean"],
                                ascending=[False, False]).iterrows():
    print(f"  {int(_r['seed']):>7}{_r['evasion']:>10.4f}"
          f"{'robust' if _r['robust'] else 'vulnerable':>13}"
          f"{_r['margin_mean']:>14.3f}{_r['margin_median']:>10.3f}"
          f"{_r['margin_on_rf_flips']:>11.3f}")

_rob = a15_df[a15_df.robust]["margin_mean"].values
_vul = a15_df[~a15_df.robust]["margin_mean"].values
print(f"\n  robust     n={len(_rob)}  range [{_rob.min():.3f}, {_rob.max():.3f}]"
      if len(_rob) else "\n  robust     n=0")
print(f"  vulnerable n={len(_vul)}  range [{_vul.min():.3f}, {_vul.max():.3f}]"
      if len(_vul) else "  vulnerable n=0")

if len(_rob) == 0 or len(_vul) == 0:
    _verdict = "not testable (only one mode occurred in this sweep)"
    print(f"\n  {_verdict}")
else:
    _separated = _rob.min() > _vul.max()
    _u, _p = _st15.mannwhitneyu(_rob, _vul, alternative="greater")
    _rb = 2 * _u / (len(_rob) * len(_vul)) - 1  # Rank-biserial
    print(f"\n  PRIMARY  complete separation: "
          f"min(robust)={_rob.min():.3f} > max(vulnerable)={_vul.max():.3f} "
          f"-> {_separated}")
    print(f"  SECONDARY Mann-Whitney U={_u:.1f}  p={_p:.4f}  "
          f"rank-biserial={_rb:+.3f}")
    print(f"            (with n={len(_rob)} and {len(_vul)} the smallest "
          f"attainable p is "
          f"{1/math.comb(len(_rob)+len(_vul), len(_rob)):.4f})")
    if _separated:
        _thr = (_rob.min() + _vul.max()) / 2
        _verdict = "H1 supported: margin separates the modes"
        print(f"\n  {_verdict}.")
        print(f"  A threshold at {_thr:.3f} classifies every adapter in this")
        print("  sweep correctly. This is a diagnostic a practitioner could")
        print("  apply without running an attack, and it should be validated on")
        print("  seeds outside this set before being relied upon.")
    else:
        _thr = None
        _verdict = "H1 falsified: the margin ranges overlap"
        print(f"\n  {_verdict}.")
        print("  The mean difference between groups may still be nonzero, but an")
        print("  overlapping quantity cannot classify an individual adapter,")
        print("  which is what the hypothesis claimed. The observation in A14 was")
        print("  a difference between two runs, not between the modes.")
        print("  This strengthens the principal finding: with margin added to")
        print("  the six quantities screened in A13, seven candidates now fail")
        print("  to indicate the mode, so a practitioner cannot determine which")
        print("  adapter they hold without running the attack.")

# Secondary definitions, reported but not tested
print(f"\n  Secondary margin definitions (not the pre-registered test):")
for _c in ("margin_median", "margin_on_rf_flips"):
    if len(_rob) and len(_vul):
        _a, _b = a15_df[a15_df.robust][_c].values, a15_df[~a15_df.robust][_c].values
        print(f"    {_c:<20} robust [{_a.min():.3f}, {_a.max():.3f}]  "
              f"vulnerable [{_b.min():.3f}, {_b.max():.3f}]  "
              f"separated={_a.min() > _b.max()}")


with open("/kaggle/working/a15_result.json", "w") as _f:
    json.dump({"prediction": a15_pred, "verdict": _verdict,
               "robust_margins": _rob.tolist() if len(_rob) else [],
               "vulnerable_margins": _vul.tolist() if len(_vul) else [],
               "rows": a15_rows}, _f, indent=2)
print(f"\n  Saved -> a15_margin_test.csv, a15_result.json, "
      f"a15_prediction.json")
print(f"A15 completed in {(time.time() - a15_t0)/60:.1f} min")
