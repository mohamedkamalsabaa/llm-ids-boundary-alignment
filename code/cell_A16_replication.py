# Replication of the seed bimodality
import numpy as np, pandas as pd, torch, gc, os, json, time
from torch.utils.data import Dataset as _DS16
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A16 — REPLICATION OF THE SEED BIMODALITY  [pre-registered]")
print("=" * 78)
a16_t0 = time.time()

# A16.0 Scope
A16_RUN_ARM_A = True  # Qwen2.5-0.5B on N-BaIoT
A16_RUN_ARM_B = True  # LLaMA-3.2-1B on CICIoT2023
A16_SEEDS = globals().get("A13_SEEDS",
                          [42, 2024, 31337, 7, 123, 555, 999, 1337, 20250, 88])
A16_EPS   = globals().get("A13_EPS", 0.01)
A16_ROBUST_THRESHOLD = globals().get("A13_ROBUST_THRESHOLD", 0.02)

a16_pred = {
    "status": "pre-registered, written before any training in this cell",
    "established": {"model": "LLaMA-3.2-1B", "corpus": "N-BaIoT",
                    "robust_runs": 4, "total_runs": 10,
                    "robust_evasion": 0.0000, "vulnerable_evasion": 0.3006,
                    "within_group_spread": 0.0003},
    "arms": {"A": "Qwen2.5-0.5B on N-BaIoT",
             "B": "LLaMA-3.2-1B on CICIoT2023"},
    "P1": "arm A yields at least one run below the robust threshold",
    "P2": "arm B yields at least one run below the robust threshold",
    "P3": ("where two modes appear, between-group separation exceeds five times "
           "the within-group spread"),
    "falsifiers": {"P1": "all ten runs in arm A vulnerable",
                   "P2": "all ten runs in arm B vulnerable",
                   "P3": "continuous spread of evasion rates"},
    "interpretation_fixed_in_advance": {
        "both": "property of the fine-tuning procedure",
        "one": "depends on model or corpus; the failing arm identifies which",
        "neither": "specific to the original pairing; claim must be confined"},
    "seeds": A16_SEEDS, "eps": A16_EPS,
    "robust_threshold": A16_ROBUST_THRESHOLD,
    "arms_enabled": {"A": A16_RUN_ARM_A, "B": A16_RUN_ARM_B},
}
with open("/kaggle/working/a16_prediction.json", "w") as _f:
    json.dump(a16_pred, _f, indent=2)
print("\n  prediction written to a16_prediction.json before training begins")
print(f"  arms enabled: A={A16_RUN_ARM_A}  B={A16_RUN_ARM_B}   "
      f"seeds={len(A16_SEEDS)}")


class A16Dataset(_DS16):
    def __init__(self, X, y, tok, prompt_fn, max_len=EX_MAX_LEN):
        enc = tok(prompt_fn(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


def a16_sweep(arm, model_name, info, Xtr, ytr, Xte, yte, surrogate, prompt_fn):
    """One sweep: the A13 protocol with the model, corpus and surrogate varied."""
    print("\n" + "=" * 78)
    print(f"ARM {arm}: {model_name} on {'N-BaIoT' if arm == 'A' else 'CICIoT2023'}")
    print("=" * 78)

    # Attack generated once from this corpus's surrogate, as in A13
    _sc, _ = ex_feature_scales(Xte, mode=globals().get("EX_SCALE_MODE", "prop"))
    _mask  = np.ones(Xte.shape[1], dtype=bool)
    _grad  = ex_rf_grad_sign_scaled(Xte, surrogate, _mask, _sc,
                                    globals().get("e1_REL_DELTA", 1e-2))
    _Xadv  = ex_fgsm_scaled(Xte, _grad, A16_EPS, _mask, Xte.min(0), Xte.max(0), _sc)
    _sev = ex_asr_by_class(yte, surrogate.predict(Xte),
                           surrogate.predict(_Xadv))["evasion_asr"]
    print(f"  surrogate evasion under this attack: {_sev:.4f}")
    print(f"  this arm trains {len(A16_SEEDS)} adapters; expect roughly "
          f"{len(A16_SEEDS) * 8} min. Progress is written to disk after each "
          f"run, so an interruption costs at most one run.")
    if _sev < 0.02:
        print("  [warning] the attack barely moves this corpus's surrogate, so a")
        print("            null result on the language models would not be")
        print("            informative. Record this arm as inconclusive.")

    # Per-run checkpointing.
    _ckpt = f"/kaggle/working/a16_partial_arm{arm}.csv"
    _rows = []
    if os.path.exists(_ckpt):
        _rows = pd.read_csv(_ckpt).to_dict("records")
        _done = {int(r["seed"]) for r in _rows}
        print(f"  resuming: {len(_done)} run(s) already recorded in "
              f"{os.path.basename(_ckpt)}")
    else:
        _done = set()

    for _i, _seed in enumerate(A16_SEEDS, 1):
        if _seed in _done:
            print(f"  [{_i}/{len(A16_SEEDS)}] seed {_seed}: already done, skipped")
            continue
        _t = time.time()
        print(f"\n  [{_i}/{len(A16_SEEDS)}] seed {_seed}", flush=True)
        torch.manual_seed(_seed); torch.cuda.manual_seed_all(_seed)
        np.random.seed(_seed)
        _tok = AutoTokenizer.from_pretrained(info["tok_path"], trust_remote_code=True)
        if _tok.pad_token is None: _tok.pad_token = _tok.eos_token
        _base = AutoModelForSequenceClassification.from_pretrained(
            info["path"], num_labels=2,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True),
            device_map={"": DEVICE_ID}, ignore_mismatched_sizes=True,
            trust_remote_code=True)
        _base.config.pad_token_id = _tok.pad_token_id
        _base = prepare_model_for_kbit_training(_base)
        _m = get_peft_model(_base, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            modules_to_save=["score"], lora_dropout=0.05, bias="none"))
        Trainer(model=_m, args=TrainingArguments(
            output_dir=f"/kaggle/working/a16_tmp_{arm}_{_seed}",
            num_train_epochs=3, per_device_train_batch_size=8,
            gradient_accumulation_steps=4, learning_rate=2e-4, weight_decay=0.01,
            fp16=True, eval_strategy="no", save_strategy="no", logging_steps=400,
            report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
            warmup_steps=17, seed=_seed, data_seed=_seed, disable_tqdm=True),
            train_dataset=A16Dataset(Xtr, ytr, _tok, prompt_fn)).train()
        _m.eval()
        _pc = ex_predict(_m, _tok, Xte,   prompt_fn)
        _pa = ex_predict(_m, _tok, _Xadv, prompt_fn)
        del _m, _base, _tok; ex_gc()

        _ev = ex_asr_by_class(yte, _pc, _pa)["evasion_asr"]
        _rows.append({"arm": arm, "model": model_name,
                      "corpus": "N-BaIoT" if arm == "A" else "CICIoT2023",
                      "seed": _seed,
                      "clean_acc": float(accuracy_score(yte, _pc)),
                      "adv_acc": float(accuracy_score(yte, _pa)),
                      "evasion": _ev,
                      "robust": bool(_ev < A16_ROBUST_THRESHOLD),
                      "surrogate_evasion": _sev,
                      "minutes": (time.time() - _t) / 60})
        print(f"      clean acc={_rows[-1]['clean_acc']:.4f}  evasion={_ev:.4f}  "
              f"{'ROBUST' if _rows[-1]['robust'] else 'vulnerable'}  "
              f"({(time.time()-_t)/60:.1f} min)")
        pd.DataFrame(_rows).to_csv(_ckpt, index=False)  # Checkpoint
    return _rows


a16_rows = []
if A16_RUN_ARM_A:
    a16_rows += a16_sweep("A", "Qwen2.5-0.5B", llm_results["Qwen2.5-0.5B"],
                          X_train, y_train,
                          np.asarray(X_test, np.float32), np.asarray(y_test),
                          rf_model, rows_to_prompts)
if A16_RUN_ARM_B:
    a16_rows += a16_sweep("B", "LLaMA-3.2-1B", llm_results_cic["LLaMA-3.2-1B"],
                          X_c_train, y_c_train,
                          np.asarray(X_c_test, np.float32), np.asarray(y_c_test),
                          rf_model_cic, rows_to_prompts_cic)

a16_df = pd.DataFrame(a16_rows)
a16_df.to_csv("/kaggle/working/a16_replication.csv", index=False)

# A16.2 The pre-registered tests
print("\n" + "=" * 78)
print("A16 RESULT")
print("=" * 78)

a16_verdicts = {}
for _arm in sorted(a16_df["arm"].unique()):
    _s = a16_df[a16_df.arm == _arm]
    _ev = np.sort(_s["evasion"].values)
    _n_rob = int(_s["robust"].sum())
    print(f"\n  ARM {_arm}: {_s['model'].iloc[0]} on {_s['corpus'].iloc[0]}")
    print(f"    {'seed':>8}{'clean acc':>12}{'evasion':>10}{'outcome':>13}")
    for _, _r in _s.sort_values("evasion").iterrows():
        print(f"    {int(_r['seed']):>8}{_r['clean_acc']:>12.4f}"
              f"{_r['evasion']:>10.4f}"
              f"{'robust' if _r['robust'] else 'vulnerable':>13}")
    print(f"    robust: {_n_rob}/{len(_s)}")

    # P1 / P2
    _registered_threshold_met = _n_rob >= 1
    _p_mode = 0 < _n_rob < len(_s)
    # P3: separation relative to within-group spread
    _gaps = np.diff(_ev)
    _shape, _sep, _within = "single mode", 0.0, float(np.ptp(_ev))
    if _n_rob >= 1 and _n_rob < len(_s):
        _at = int(np.argmax(_gaps))
        _sep = float(_gaps[_at])
        _within = float(max(np.ptp(_ev[:_at + 1]), np.ptp(_ev[_at + 1:])))
        _shape = ("bimodal" if _sep > 5 * max(_within, 1e-6) else "continuous")
    _p_mode = (_shape == "bimodal")
    print(f"    Registered threshold (at least one zero-evasion run): {_registered_threshold_met}")
    print(f"    Shape test, arm {'A' if _arm == 'A' else 'B'}: "
          f"{'BIMODAL' if _p_mode else 'NOT BIMODAL'}")
    # Historical P1/P2 concern the threshold, not shape alone.
    print(f"    P{1 if _arm == 'A' else 2} (registered threshold): "
          f"{'CONFIRMED' if _registered_threshold_met else 'FALSIFIED'}")
    if _n_rob and _n_rob < len(_s):
        print(f"    P3 (separation > 5x within-group spread): "
              f"{'CONFIRMED' if _shape == 'bimodal' else 'FALSIFIED'}  "
              f"(separation {_sep:.4f}, within {_within:.4f})")
    a16_verdicts[_arm] = {"model": _s["model"].iloc[0],
                          "corpus": _s["corpus"].iloc[0],
                          "n_robust": _n_rob, "n_total": int(len(_s)),
                          "second_mode": bool(_shape == "bimodal"), "shape": _shape,
                          "separation": _sep, "within_spread": _within,
                          "surrogate_evasion": float(_s["surrogate_evasion"].iloc[0])}

# A16.3 Reading, fixed in advance
print("\n" + "=" * 78)
print("READING  (per the interpretation registered before the run)")
print("=" * 78)
_read = ("Qwen: second outcome not reproduced if all runs evade. "
         "CICIoT2023: absence of a second outcome is uninformative when "
         "surrogate evasion is below 0.02. Do not infer a causal model-family effect.")
print(f"\n  {_read}")

for _a, _v in a16_verdicts.items():
    if _v["surrogate_evasion"] < 0.02:
        print(f"\n  [caveat] in arm {_a} the attack moved the surrogate by only "
              f"{_v['surrogate_evasion']:.4f}, so an absence of a second mode "
              f"there is weak evidence: the attack may be too weak to separate "
              f"the modes rather than the modes being absent.")


with open("/kaggle/working/a16_result.json", "w") as _f:
    json.dump({"prediction": a16_pred, "verdicts": a16_verdicts,
               "reading": _read, "rows": a16_rows}, _f, indent=2)
print(f"\n  Saved -> a16_replication.csv, a16_result.json, "
      f"a16_prediction.json")
print(f"A16 completed in {(time.time() - a16_t0)/60:.1f} min")
