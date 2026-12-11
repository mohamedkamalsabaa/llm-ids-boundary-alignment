# Is the robustness mode a function of the seed?
import numpy as np, pandas as pd, torch, gc, os, json, time, itertools
from torch.utils.data import Dataset as _DS18
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A18 — IS THE ROBUSTNESS MODE A FUNCTION OF THE SEED?  [pre-registered]")
print("=" * 78)
a18_t0 = time.time()

A18_MODEL     = globals().get("A13_MODEL", "LLaMA-3.2-1B")
A18_SEED      = 42  # A seed observed vulnerable in both earlier sweeps
A18_N_REPEATS = 5
A18_EPS       = globals().get("A13_EPS", 0.01)
A18_ROBUST_THRESHOLD = globals().get("A13_ROBUST_THRESHOLD", 0.02)
A18_RUN_DETERMINISTIC_ARM = True

a18_pred = {
    "status": "pre-registered, written before any training in this cell",
    "H_seed": "outcome is a deterministic function of the seed",
    "H_run": "outcome varies between runs at a fixed seed",
    "design": {"arm1": f"seed {A18_SEED} repeated {A18_N_REPEATS}x, default backend",
               "arm2": f"seed {A18_SEED} repeated {A18_N_REPEATS}x, deterministic kernels"},
    "primary_statistic": ("number of distinct outcomes within an arm, by evasion "
                          "rate and by failure-set identity"),
    "falsifier_H_seed": "any arm produces more than one outcome",
    "motivating_observation": {
        "sweep_1_robust": [31337, 1337, 999, 555],
        "sweep_2_robust": [2024, 31337, 999, 123, 1337, 88],
        "seeds_that_changed_side": [555, 88, 123, 2024],
        "evasion_values_both_sweeps": [0.0, 0.3006012024048096]},
    "model": A18_MODEL, "eps": A18_EPS,
    "robust_threshold": A18_ROBUST_THRESHOLD,
}
with open("/kaggle/working/a18_prediction.json", "w") as _f:
    json.dump(a18_pred, _f, indent=2)
print(f"\n  prediction written before training; seed={A18_SEED}, "
      f"repeats={A18_N_REPEATS} per arm")

# A18.1 One attack, shared by every run
a18_X, a18_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a18_scales, _ = ex_feature_scales(a18_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a18_mask = np.ones(a18_X.shape[1], dtype=bool)
a18_grad = ex_rf_grad_sign_scaled(a18_X, rf_model, a18_mask, a18_scales,
                                  globals().get("e1_REL_DELTA", 1e-2))
a18_X_adv = ex_fgsm_scaled(a18_X, a18_grad, A18_EPS, a18_mask,
                           a18_X.min(0), a18_X.max(0), a18_scales)
print(f"  attack fixed; surrogate evasion = "
      f"{ex_asr_by_class(a18_y, rf_model.predict(a18_X), rf_model.predict(a18_X_adv))['evasion_asr']:.6f}")


class A18Dataset(_DS18):
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


def a18_set_backend(deterministic):
    """Toggle the backend controls that govern reduction order and algorithm choice."""
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as _e:
            print(f"    [note] deterministic algorithms unavailable: {_e}")
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass


def a18_one_run(seed, tag):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
    _i = llm_results[A18_MODEL]
    tok = AutoTokenizer.from_pretrained(_i["tok_path"], trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        _i["path"], num_labels=2,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True),
        device_map={"": DEVICE_ID}, ignore_mismatched_sizes=True,
        trust_remote_code=True)
    base.config.pad_token_id = tok.pad_token_id
    base = prepare_model_for_kbit_training(base)
    m = get_peft_model(base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        modules_to_save=["score"], lora_dropout=0.05, bias="none"))
    Trainer(model=m, args=TrainingArguments(
        output_dir=f"/kaggle/working/a18_tmp_{tag}",
        num_train_epochs=3, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, learning_rate=2e-4, weight_decay=0.01,
        fp16=True, eval_strategy="no", save_strategy="no", logging_steps=400,
        report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
        warmup_steps=17, seed=seed, data_seed=seed, disable_tqdm=True),
        train_dataset=A18Dataset(X_train, y_train, tok)).train()
    m.eval()
    pc = ex_predict(m, tok, a18_X,     rows_to_prompts)
    pa = ex_predict(m, tok, a18_X_adv, rows_to_prompts)
    norm = float(sum(p.detach().float().norm().item() ** 2
                     for p in m.parameters() if p.requires_grad) ** 0.5)
    del m, base, tok; ex_gc()
    return pc, pa, norm


# A18.2 The two arms
a18_rows, a18_fail = [], {}
for _arm, _det in (("default", False),) + \
                  ((("deterministic", True),) if A18_RUN_DETERMINISTIC_ARM else ()):
    print("\n" + "=" * 78)
    print(f"ARM: {_arm} backend   (seed {A18_SEED}, {A18_N_REPEATS} repeats)")
    print("=" * 78)
    a18_set_backend(_det)
    for _r in range(1, A18_N_REPEATS + 1):
        _t = time.time()
        _pc, _pa, _norm = a18_one_run(A18_SEED, f"{_arm}_{_r}")
        _cls = ex_asr_by_class(a18_y, _pc, _pa)
        _ev = _cls["evasion_asr"]
        _flips = _pc != _pa
        a18_fail[(_arm, _r)] = _flips
        a18_rows.append({
            "arm": _arm, "repeat": _r, "seed": A18_SEED,
            "clean_acc": float(accuracy_score(a18_y, _pc)),
            "evasion": _ev, "robust": bool(_ev < A18_ROBUST_THRESHOLD),
            "n_flips": int(_flips.sum()), "adapter_norm": _norm,
            "minutes": (time.time() - _t) / 60})
        print(f"  repeat {_r}: clean={a18_rows[-1]['clean_acc']:.4f}  "
              f"evasion={_ev:.6f}  flips={int(_flips.sum())}  "
              f"{'ROBUST' if a18_rows[-1]['robust'] else 'vulnerable'}  "
              f"({(time.time()-_t)/60:.1f} min)")

a18_set_backend(False)  # Restore the default backend for later cells
a18_df = pd.DataFrame(a18_rows)
a18_df.to_csv("/kaggle/working/a18_determinism.csv", index=False)

# A18.3 The pre-registered test
print("\n" + "=" * 78)
print("A18 RESULT")
print("=" * 78)

a18_summary = {}
for _arm, _g in a18_df.groupby("arm"):
    _ev = _g["evasion"].round(6).unique()
    _n_rob = int(_g["robust"].sum())
    # Failure-set identity: do runs with the same evasion rate fail alike?
    _keys = [(r.arm, r.repeat) for r in _g.itertuples()]
    _pairs = []
    for _a, _b in itertools.combinations(_keys, 2):
        _fa, _fb = a18_fail[_a], a18_fail[_b]
        _pairs.append({"a": _a[1], "b": _b[1],
                       "identical": bool(np.array_equal(_fa, _fb)),
                       "jaccard": (float((_fa & _fb).sum() / max((_fa | _fb).sum(), 1)))})
    _all_same_set = all(p["identical"] for p in _pairs) if _pairs else True
    a18_summary[_arm] = {"distinct_evasion_values": [float(v) for v in _ev],
                         "n_distinct": int(len(_ev)),
                         "robust": _n_rob, "total": int(len(_g)),
                         "clean_acc_range": [float(_g.clean_acc.min()),
                                             float(_g.clean_acc.max())],
                         "all_failure_sets_identical": _all_same_set,
                         "pairwise": _pairs}
    print(f"\n  ARM {_arm}:")
    print(f"    evasion values observed : {[round(float(v),6) for v in _ev]}")
    print(f"    robust runs             : {_n_rob}/{len(_g)}")
    print(f"    clean accuracy range    : [{_g.clean_acc.min():.4f}, "
          f"{_g.clean_acc.max():.4f}]")
    print(f"    failure sets identical across repeats: {_all_same_set}")
    if _pairs and not _all_same_set:
        _j = [p["jaccard"] for p in _pairs]
        print(f"    pairwise failure-set Jaccard: min={min(_j):.4f} "
              f"max={max(_j):.4f}")

_arm1 = a18_summary.get("default", {})
_arm2 = a18_summary.get("deterministic", {})
print("\n" + "=" * 78)
print("VERDICT")
print("=" * 78)
if _arm1.get("n_distinct", 0) > 1:
    if _arm2 and _arm2.get("n_distinct", 0) == 1:
        a18_verdict = "H_run: run-to-run nondeterminism, removable by deterministic kernels"
        print(f"\n  {a18_verdict}.")
        print("  At a fixed seed the default backend produced more than one")
        print("  outcome, and enabling deterministic kernels produced exactly")
        print("  one. The variation therefore comes from algorithm selection and")
        print("  reduction order, not from anything the seed controls. A")
        print("  robustness figure reported without deterministic kernels is not")
        print("  reproducible even by its own authors at the same seed.")
    else:
        a18_verdict = "H_run: run-to-run nondeterminism, not removed by the backend controls"
        print(f"\n  {a18_verdict}.")
        print("  Both arms produced more than one outcome, so the source lies")
        print("  outside the controls applied here. Report as unresolved and")
        print("  state which controls were tried.")
elif _arm1.get("n_distinct", 0) == 1:
    a18_verdict = "H_seed: the outcome is constant at a fixed seed within this session"
    print(f"\n  {a18_verdict}.")
    print("  Repeats at one seed agreed. The disagreement between the two")
    print("  earlier sweeps must then come from something that differed between")
    print("  those sessions rather than from run-to-run variation. Check, in")
    print("  order: library versions (torch, transformers, peft, bitsandbytes),")
    print("  the GPU and driver, and whether the training split was rebuilt")
    print("  identically. Record whichever differed; it becomes the factor the")
    print("  paper must report alongside the seed.")
else:
    a18_verdict = "inconclusive (no runs completed)"
    print(f"\n  {a18_verdict}")

print("\n  What this licenses in the manuscript:")
if _arm1.get("n_distinct", 0) > 1:
    print("  * Say that robustness is not reproducible at a fixed seed, and give")
    print("    the number of distinct outcomes observed across repeats.")
    print("  * Do NOT call the phenomenon seed-dependent; the seed is not the")
    print("    variable that carries it.")
else:
    print("  * Say that the outcome is stable within a session at a fixed seed,")
    print("    and that it differed across sessions, naming the factor found.")
print("  * Either way, report that clean accuracy stayed within "
      f"{_arm1.get('clean_acc_range', ['?','?'])} and did not indicate the outcome.")


with open("/kaggle/working/a18_result.json", "w") as _f:
    json.dump({"prediction": a18_pred, "verdict": a18_verdict,
               "per_arm": a18_summary, "rows": a18_rows}, _f, indent=2, default=float)
print(f"\n  Saved -> a18_determinism.csv, a18_result.json, "
      f"a18_prediction.json")
print(f"A18 completed in {(time.time() - a18_t0)/60:.1f} min")
