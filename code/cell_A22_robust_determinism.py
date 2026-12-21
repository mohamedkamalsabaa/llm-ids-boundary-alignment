# Is the robust outcome as reproducible as the vulnerable one?
import numpy as np, pandas as pd, torch, os, json, time, itertools
from torch.utils.data import Dataset as _DS22
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A22 — REPRODUCIBILITY OF THE ROBUST OUTCOME  [pre-registered]")
print("=" * 78)
a22_t0 = time.time()

A22_MODEL      = globals().get("A13_MODEL", "LLaMA-3.2-1B")
A22_N_REPEATS  = 5
A22_EPS        = globals().get("A13_EPS", 0.01)
A22_ROBUST_THRESHOLD = globals().get("A13_ROBUST_THRESHOLD", 0.02)

_src = (a13_df if "a13_df" in globals()
        else pd.read_csv("/kaggle/working/a13_seed_distribution.csv"))
A22_SEED = int(_src[_src.robust].sort_values("seed")["seed"].iloc[0])

a22_pred = {
    "status": "pre-registered, written before any training in this cell",
    "H_sym": "the robust outcome repeats exactly across runs at a fixed seed",
    "H_asym": "the robust outcome varies across runs at a fixed seed",
    "statistic": ("number of distinct outcomes across repeats, by evasion "
                  "rate and by the identity of flipped samples"),
    "falsifier_H_sym": "more than one outcome in either respect",
    "context": {"A18_tested_seed": 42, "A18_mode": "vulnerable",
                "A18_result": "one outcome in 10 runs, identical failure sets"},
    "model": A22_MODEL, "seed": A22_SEED, "repeats": A22_N_REPEATS,
    "eps": A22_EPS,
}
with open("/kaggle/working/a22_prediction.json", "w") as _f:
    json.dump(a22_pred, _f, indent=2)
print(f"\n  seed {A22_SEED} (robust in the sweep), {A22_N_REPEATS} repeats")
print(f"  A18 established the same property for a vulnerable seed")

# A22.1 The fixed attack, identical to A13 and A18
a22_X, a22_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a22_scales, _ = ex_feature_scales(a22_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a22_mask = np.ones(a22_X.shape[1], dtype=bool)
a22_grad = ex_rf_grad_sign_scaled(a22_X, rf_model, a22_mask, a22_scales,
                                  globals().get("e1_REL_DELTA", 1e-5))
a22_X_adv = ex_fgsm_scaled(a22_X, a22_grad, A22_EPS, a22_mask,
                           a22_X.min(0), a22_X.max(0), a22_scales)
print(f"  attack fixed; surrogate evasion = "
      f"{ex_asr_by_class(a22_y, rf_model.predict(a22_X), rf_model.predict(a22_X_adv))['evasion_asr']:.6f}")


class A22Dataset(_DS22):
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


# A22.2 Repeats, checkpointed
_ckpt = "/kaggle/working/a22_partial.csv"
a22_rows = pd.read_csv(_ckpt).to_dict("records") if os.path.exists(_ckpt) else []
_done = {int(r["repeat"]) for r in a22_rows}
a22_flipsets = {}
_info = llm_results[A22_MODEL]

for _r in range(1, A22_N_REPEATS + 1):
    if _r in _done:
        print(f"  repeat {_r}: already recorded, skipped")
        continue
    _t = time.time()
    torch.manual_seed(A22_SEED); torch.cuda.manual_seed_all(A22_SEED)
    np.random.seed(A22_SEED)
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
    _tr = Trainer(model=_m, args=TrainingArguments(
        output_dir=f"/kaggle/working/a22_tmp_{_r}",
        num_train_epochs=3, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, learning_rate=2e-4, weight_decay=0.01,
        fp16=True, eval_strategy="no", save_strategy="no", logging_steps=400,
        report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
        warmup_steps=17, seed=A22_SEED, data_seed=A22_SEED, disable_tqdm=True),
        train_dataset=A22Dataset(X_train, y_train, _tok))
    _out = _tr.train()
    _m.eval()
    _pc = ex_predict(_m, _tok, a22_X,     rows_to_prompts)
    _pa = ex_predict(_m, _tok, a22_X_adv, rows_to_prompts)
    del _m, _base, _tok, _tr; ex_gc()

    _ev = ex_asr_by_class(a22_y, _pc, _pa)["evasion_asr"]
    _flips = np.flatnonzero(_pc != _pa)
    a22_flipsets[_r] = _flips
    np.save(f"/kaggle/working/a22_flips_{_r}.npy", _flips)
    a22_rows.append({"repeat": _r, "seed": A22_SEED,
                     "clean_acc": float(accuracy_score(a22_y, _pc)),
                     "evasion": _ev,
                     "robust": bool(_ev < A22_ROBUST_THRESHOLD),
                     "n_flips": int(len(_flips)),
                     "train_loss": float(_out.training_loss),
                     "minutes": (time.time() - _t) / 60})
    pd.DataFrame(a22_rows).to_csv(_ckpt, index=False)
    print(f"  repeat {_r}: clean={a22_rows[-1]['clean_acc']:.4f}  "
          f"evasion={_ev:.6f}  flips={len(_flips)}  "
          f"loss={a22_rows[-1]['train_loss']:.4f}  "
          f"({(time.time()-_t)/60:.1f} min)")

for _r in range(1, A22_N_REPEATS + 1):
    _f = f"/kaggle/working/a22_flips_{_r}.npy"
    if _r not in a22_flipsets and os.path.exists(_f):
        a22_flipsets[_r] = np.load(_f)

a22_df = pd.DataFrame(a22_rows).sort_values("repeat")
a22_df.to_csv("/kaggle/working/a22_robust_determinism.csv", index=False)

# A22.3 The pre-registered test
print("\n" + "=" * 78)
print("A22 RESULT")
print("=" * 78)
_n_ev = a22_df["evasion"].round(6).nunique()
_pairs = [(a, b) for a, b in itertools.combinations(sorted(a22_flipsets), 2)]
_same = all(np.array_equal(a22_flipsets[a], a22_flipsets[b]) for a, b in _pairs)
print(f"\n  distinct evasion values : {sorted(a22_df.evasion.round(6).unique())}")
print(f"  robust runs             : {int(a22_df.robust.sum())}/{len(a22_df)}")
print(f"  clean accuracy          : [{a22_df.clean_acc.min():.4f}, "
      f"{a22_df.clean_acc.max():.4f}]")
print(f"  flipped-sample counts   : {sorted(a22_df.n_flips.unique())}")
print(f"  flipped sets identical  : {_same}")
print(f"  training loss           : {sorted(a22_df.train_loss.round(4).unique())}")

if _n_ev == 1 and _same:
    a22_verdict = "H_sym supported: the robust outcome repeats exactly"
    print(f"\n  {a22_verdict}.")
    print("  Both tested outcomes are reproducible at a fixed seed WITHIN this")
    print("  session: A18 established it for a vulnerable seed and this cell")
    print("  for a robust one. That is the claim the measurement supports.")
    print("  It is not yet 'fixed by the configuration': two earlier sweeps in")
    print("  different environments disagreed on four seeds of ten, and no")
    print("  fresh-session replication of a robust seed has been run. State")
    print("  the scope as within-session until one has.")
elif _n_ev == 1:
    a22_verdict = "partially supported: same rate, different samples"
    print(f"\n  {a22_verdict}.")
    print("  The evasion rate repeats but the few flipped samples differ")
    print("  between runs, so the rate is stable while the boundary near those")
    print("  samples is not. Report the rate as reproducible and the failure")
    print("  set as not.")
else:
    a22_verdict = "H_sym falsified: the robust outcome varies across runs"
    print(f"\n  {a22_verdict}.")
    print("  A seed that produced a robust adapter does not always do so. The")
    print("  asymmetry matters: the vulnerable outcome repeats exactly (A18)")
    print("  and the robust one does not, which means robustness here is the")
    print("  less reliable of the two states and should be described as a draw")
    print("  rather than as a property of the configuration.")

with open("/kaggle/working/a22_result.json", "w") as _f:
    json.dump({"prediction": a22_pred, "verdict": a22_verdict,
               "distinct_evasion": int(_n_ev),
               "flip_sets_identical": bool(_same),
               "rows": a22_rows}, _f, indent=2, default=float)
print(f"\n  Saved -> a22_robust_determinism.csv / .json")
print(f"A22 completed in {(time.time() - a22_t0)/60:.1f} min")
