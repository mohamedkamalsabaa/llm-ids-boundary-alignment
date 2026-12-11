# Distribution of adversarial robustness over training seeds
import numpy as np, pandas as pd, torch, gc, os, json, time
from torch.utils.data import Dataset as _DS13
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A13 — SEED DISTRIBUTION OF ADVERSARIAL ROBUSTNESS")
print("=" * 78)

a13_t0 = time.time()

# A13.0 Scope
A13_MODEL = "LLaMA-3.2-1B"  # The model that showed the instability
A13_SEEDS = [42, 2024, 31337, 7, 123, 555, 999, 1337, 20250, 88]
A13_EPS   = 0.01
A13_ROBUST_THRESHOLD = 0.02  # Evasion below this counts as robust

# Recipe, transcribed from the published cell and not to be altered
a13_EPOCHS, a13_BS, a13_GRAD_ACC = 3, 8, 4
a13_LR, a13_WD, a13_CLIP         = 2e-4, 0.01, 0.3
a13_WARMUP, a13_LOG, a13_WORKERS = 17, 30, 2

assert A13_MODEL in llm_results, f"{A13_MODEL} not in llm_results"
_info = llm_results[A13_MODEL]
print(f"\n  model: {A13_MODEL}   seeds: {len(A13_SEEDS)}")
print(f"  recipe: {a13_EPOCHS} epochs, batch {a13_BS} x {a13_GRAD_ACC}, "
      f"lr {a13_LR}, wd {a13_WD}, warmup {a13_WARMUP}, clip {a13_CLIP}")
print(f"  attack: FGSM at eps={A13_EPS}, proportional budget, fixed surrogate")
print(f"  estimated runtime: {len(A13_SEEDS) * 8} min")

# A13.1 One adversarial set, shared by every run
a13_X, a13_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a13_scales, _ = ex_feature_scales(a13_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a13_mask = np.ones(a13_X.shape[1], dtype=bool)
a13_grad = ex_rf_grad_sign_scaled(a13_X, rf_model, a13_mask, a13_scales,
                                  globals().get("e1_REL_DELTA", 1e-2))
a13_X_adv = ex_fgsm_scaled(a13_X, a13_grad, A13_EPS, a13_mask,
                           a13_X.min(0), a13_X.max(0), a13_scales)
print(f"  adversarial set fixed; surrogate evasion = "
      f"{ex_asr_by_class(a13_y, rf_model.predict(a13_X), rf_model.predict(a13_X_adv))['evasion_asr']:.4f}")


class A13Dataset(_DS13):
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


class A13LossLog(Trainer):
    """Trainer that keeps the logged losses so they can be screened in Q3."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw); self.loss_trace = []
    def log(self, logs, *a, **kw):
        if "loss" in logs:
            self.loss_trace.append(float(logs["loss"]))
        super().log(logs, *a, **kw)


# A13.2 The sweep
a13_rows = []
for _i, _seed in enumerate(A13_SEEDS, 1):
    _t = time.time()
    print("\n" + "-" * 78)
    print(f"[{_i}/{len(A13_SEEDS)}]  seed {_seed}")
    print("-" * 78)

    torch.manual_seed(_seed); torch.cuda.manual_seed_all(_seed); np.random.seed(_seed)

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
    _model = get_peft_model(_base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        modules_to_save=["score"], lora_dropout=0.05, bias="none"))

    _tr = A13LossLog(model=_model,
                     args=TrainingArguments(
                         output_dir=f"/kaggle/working/a13_tmp_{_seed}",
                         num_train_epochs=a13_EPOCHS,
                         per_device_train_batch_size=a13_BS,
                         gradient_accumulation_steps=a13_GRAD_ACC,
                         learning_rate=a13_LR, weight_decay=a13_WD, fp16=True,
                         eval_strategy="no", save_strategy="no",
                         logging_steps=a13_LOG, report_to="none",
                         dataloader_num_workers=a13_WORKERS,
                         max_grad_norm=a13_CLIP, warmup_steps=a13_WARMUP,
                         seed=_seed, data_seed=_seed, disable_tqdm=True),
                     train_dataset=A13Dataset(X_train, y_train, _tok))
    _tr.train()
    _model.eval()

    # Candidate predictors that cost nothing beyond training
    _trace = _tr.loss_trace
    _adapter_norm = float(sum(p.detach().float().norm().item() ** 2
                              for n, p in _model.named_parameters()
                              if p.requires_grad) ** 0.5)

    _pc = ex_predict(_model, _tok, a13_X,     rows_to_prompts)
    _pa = ex_predict(_model, _tok, a13_X_adv, rows_to_prompts)
    _acc = float(accuracy_score(a13_y, _pc))
    _cls = ex_asr_by_class(a13_y, _pc, _pa)
    _ev  = _cls["evasion_asr"]

    a13_rows.append({
        "seed": _seed, "clean_acc": _acc,
        "adv_acc": float(accuracy_score(a13_y, _pa)),
        "delta": float(accuracy_score(a13_y, _pa)) - _acc,
        "evasion_asr": _ev, "benign_asr": _cls["benign_asr"],
        "robust": bool(_ev < A13_ROBUST_THRESHOLD),
        "final_loss": float(_trace[-1]) if _trace else np.nan,
        "min_loss": float(min(_trace)) if _trace else np.nan,
        "mean_loss_last3": float(np.mean(_trace[-3:])) if len(_trace) >= 3 else np.nan,
        "n_loss_below_1e4": int(sum(1 for l in _trace if l < 1e-4)),
        "adapter_norm": _adapter_norm,
        "minutes": (time.time() - _t) / 60})
    print(f"  clean acc={_acc:.4f}   evasion={_ev:.4f}   "
          f"{'ROBUST' if _ev < A13_ROBUST_THRESHOLD else 'vulnerable'}   "
          f"({(time.time() - _t)/60:.1f} min)")

    del _model, _base, _tok, _tr
    ex_gc()

a13_df = pd.DataFrame(a13_rows)
a13_df.to_csv("/kaggle/working/a13_seed_distribution.csv", index=False)

# A13.3 Q1 and Q2: shape and rate
print("\n" + "=" * 78)
print("A13 RESULTS")
print("=" * 78)
print(f"\n  {'seed':>7}{'clean acc':>12}{'evasion':>10}{'outcome':>13}")
for _, _r in a13_df.sort_values("evasion_asr").iterrows():
    print(f"  {int(_r['seed']):>7}{_r['clean_acc']:>12.4f}{_r['evasion_asr']:>10.4f}"
          f"{'robust' if _r['robust'] else 'vulnerable':>13}")

_ev = a13_df["evasion_asr"].values
_n_rob = int(a13_df["robust"].sum()); _n = len(a13_df)
print(f"\n  Q2  robust runs: {_n_rob}/{_n} = {_n_rob/_n:.3f}")
# Wilson interval: appropriate for a proportion from a small sample, and it does not run
_z, _p = 1.96, _n_rob / _n
_den = 1 + _z**2 / _n
_ctr = (_p + _z**2 / (2 * _n)) / _den
_hw  = _z * np.sqrt(_p * (1 - _p) / _n + _z**2 / (4 * _n**2)) / _den
print(f"      95% Wilson interval: [{max(0, _ctr - _hw):.3f}, "
      f"{min(1, _ctr + _hw):.3f}]")

_gap = np.sort(_ev)
_gaps = np.diff(_gap)
_largest = float(_gaps.max()) if len(_gaps) else 0.0
_at = int(np.argmax(_gaps)) if len(_gaps) else 0
print(f"\n  Q1  largest gap between consecutive evasion rates: {_largest:.4f}")
print(f"      between {_gap[_at]:.4f} and {_gap[_at+1]:.4f}")
_spread_within = float(max(np.ptp(_gap[:_at+1]) if _at >= 0 else 0,
                           np.ptp(_gap[_at+1:]) if _at + 1 < len(_gap) else 0))
print(f"      widest spread within either group: {_spread_within:.4f}")
if _largest > 5 * max(_spread_within, 1e-6):
    print("      The gap between the two groups is more than five times the")
    print("      spread inside either. The outcomes separate into two clusters")
    print("      rather than varying continuously.")
    _shape = "bimodal"
else:
    print("      No dominant gap: the values are better described as continuous.")
    print("      The three earlier observations fell near the ends by chance.")
    _shape = "continuous"

# A13.4 Q3: does anything predict the outcome?
print("\n" + "-" * 78)
print("A13.4  Screening for a predictor of the outcome  [EXPLORATORY]")
print("-" * 78)
print("  Candidates below were chosen after the runs existed. Any separation")
print("  found is a hypothesis for a separate test, not a result.")
_cands = ["clean_acc", "final_loss", "min_loss", "mean_loss_last3",
          "n_loss_below_1e4", "adapter_norm"]
if a13_df["robust"].nunique() < 2:
    print("\n  Only one outcome occurred; no separation can be assessed.")
    a13_sep = []
else:
    a13_sep = []
    print(f"\n  {'candidate':<20}{'robust mean':>14}{'vulnerable mean':>18}"
          f"{'overlap':>10}")
    for _c in _cands:
        _a = a13_df.loc[a13_df.robust, _c].astype(float).dropna()
        _b = a13_df.loc[~a13_df.robust, _c].astype(float).dropna()
        if len(_a) == 0 or len(_b) == 0:
            continue
        _ov = not (_a.max() < _b.min() or _b.max() < _a.min())
        a13_sep.append({"candidate": _c, "robust_mean": float(_a.mean()),
                        "vuln_mean": float(_b.mean()), "ranges_overlap": _ov})
        print(f"  {_c:<20}{_a.mean():>14.5g}{_b.mean():>18.5g}"
              f"{'yes' if _ov else 'NO':>10}")
    _clean = [s for s in a13_sep if not s["ranges_overlap"]]
    if _clean:
        print(f"\n  Separating without overlap: {[s['candidate'] for s in _clean]}")
        print("  With this sample size a clean split can arise by chance; treat")
        print("  it as a candidate to test on fresh seeds, and say so.")
    else:
        print("\n  No candidate separates the two groups without overlap. On this")
        print("  evidence the outcome cannot be anticipated from training-time")
        print("  quantities, which is the more consequential finding: a")
        print("  practitioner cannot tell which adapter they have without")
        print("  running the attack.")


with open("/kaggle/working/a13_seed_distribution.json", "w") as _f:
    json.dump({"model": A13_MODEL, "seeds": A13_SEEDS, "eps": A13_EPS,
               "robust_threshold": A13_ROBUST_THRESHOLD,
               "n_robust": _n_rob, "n_total": _n,
               "rate": _n_rob / _n,
               "wilson_95": [max(0, _ctr - _hw), min(1, _ctr + _hw)],
               "shape": _shape, "largest_gap": _largest,
               "clean_acc_range": [float(a13_df.clean_acc.min()),
                                   float(a13_df.clean_acc.max())],
               "separation_screen_exploratory": a13_sep}, _f, indent=2)

print("\n" + "=" * 78)
print("FOR THE MANUSCRIPT")
print("=" * 78)
print(f"  Across {_n} adapters differing only in training seed, clean accuracy")
print(f"  spanned {a13_df.clean_acc.min():.4f} to {a13_df.clean_acc.max():.4f} "
      f"while the evasion rate under a")
print(f"  fixed transferred attack spanned {_ev.min():.4f} to {_ev.max():.4f}. "
      f"{_n_rob} of {_n} runs were")
print(f"  robust ({_n_rob/_n:.0%}, Wilson 95% [{max(0,_ctr-_hw):.2f}, "
      f"{min(1,_ctr+_hw):.2f}]). The distribution is {_shape}.")
print("  A robustness figure from a single training run therefore reports a")
print("  draw from this distribution, and the clean metrics do not reveal")
print("  which draw was obtained.")
print(f"\n  Saved -> a13_seed_distribution.csv / .json")
print(f"A13 completed in {(time.time() - a13_t0)/60:.1f} min")
