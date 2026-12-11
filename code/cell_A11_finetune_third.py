# Fine-tuning on the third corpus
import numpy as np, pandas as pd, torch, gc, os, json, time
from torch.utils.data import Dataset as _DS11
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.metrics import accuracy_score, f1_score

print("=" * 78)
print("A11 — FINE-TUNING ON THE THIRD CORPUS")
print("=" * 78)

a11_t0 = time.time()

# A11.0 Scope and recipe (do not tune per corpus)
A11_MODELS = ["Qwen2.5-0.5B", "Qwen2.5-1.5B", "LLaMA-3.2-1B"]
A11_SEED   = 42
a11_EPOCHS, a11_BS, a11_GRAD_ACC = 3, 8, 4
a11_LR, a11_WD, a11_CLIP         = 2e-4, 0.01, 0.3
a11_WARMUP, a11_LOG, a11_WORKERS = 17, 30, 2
a11_EVAL_BS                      = 32

for _v in ("X_t_train", "y_t_train", "X_t_test", "y_t_test",
           "rows_to_prompts_t", "llm_results", "DEVICE", "DEVICE_ID"):
    assert _v in globals(), f"missing prerequisite: {_v}"
a11_models = [m for m in A11_MODELS if m in llm_results]
assert a11_models, f"none of {A11_MODELS} present in llm_results"

print(f"\n  corpus:  {globals().get('T_NAME', 'third')}   "
      f"train={len(y_t_train)}  test={len(y_t_test)}")
print(f"  models:  {a11_models}")
print(f"  recipe:  {a11_EPOCHS} epochs, batch {a11_BS} x {a11_GRAD_ACC} accum, "
      f"lr {a11_LR}, wd {a11_WD}, warmup {a11_WARMUP}, clip {a11_CLIP}")
print("           (identical to the published cell; only the data differ)")


class A11Dataset(_DS11):
    """Tokenized prompts with labels, using this corpus's template."""
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts_t(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


llm_results_t, a11_rows = {}, []
for _name in a11_models:
    _info = llm_results[_name]
    _t = time.time()
    print("\n" + "-" * 78)
    print(f"{_name}")
    print("-" * 78)

    torch.manual_seed(A11_SEED); torch.cuda.manual_seed_all(A11_SEED)
    np.random.seed(A11_SEED)

    _tok = AutoTokenizer.from_pretrained(_info["tok_path"], trust_remote_code=True)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token

    _base = AutoModelForSequenceClassification.from_pretrained(
        _info["path"], num_labels=2,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True),
        device_map={"": DEVICE_ID}, ignore_mismatched_sizes=True,
        trust_remote_code=True)
    _base.config.pad_token_id = _tok.pad_token_id
    _base = prepare_model_for_kbit_training(_base)
    _model = get_peft_model(_base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        modules_to_save=["score"], lora_dropout=0.05, bias="none"))
    _model.print_trainable_parameters()

    _out = f"/kaggle/working/t_lora_{_name.replace('.', '-')}"
    Trainer(model=_model,
            args=TrainingArguments(
                output_dir=_out + "_tmp",
                num_train_epochs=a11_EPOCHS,
                per_device_train_batch_size=a11_BS,
                gradient_accumulation_steps=a11_GRAD_ACC,
                per_device_eval_batch_size=a11_EVAL_BS,
                learning_rate=a11_LR, weight_decay=a11_WD,
                fp16=True, eval_strategy="no", save_strategy="no",
                logging_steps=a11_LOG, report_to="none",
                dataloader_num_workers=a11_WORKERS,
                max_grad_norm=a11_CLIP, warmup_steps=a11_WARMUP,
                seed=A11_SEED, data_seed=A11_SEED, disable_tqdm=True),
            train_dataset=A11Dataset(X_t_train, y_t_train, _tok)).train()

    _model.eval()
    _model.save_pretrained(_out)
    _p  = ex_predict(_model, _tok, X_t_test, rows_to_prompts_t)
    _m  = ex_metrics(y_t_test, _p)
    _lo, _hi = ex_bootstrap_ci(y_t_test, _p)
    llm_results_t[_name] = {"path": _info["path"], "tok_path": _info["tok_path"],
                            "lora_path": _out,
                            "test_acc": _m["acc"], "test_f1": _m["f1"]}
    a11_rows.append({"model": _name, "acc": _m["acc"], "f1": _m["f1"],
                     "fpr": _m["fpr"], "ci_low": _lo, "ci_high": _hi,
                     "minutes": (time.time() - _t) / 60})
    print(f"  test accuracy={_m['acc']:.4f} [{_lo:.4f}, {_hi:.4f}]  "
          f"f1={_m['f1']:.4f}  fpr={_m['fpr']:.4f}  "
          f"({(time.time() - _t)/60:.1f} min)")
    print(f"  adapter -> {_out}")

    del _model, _base, _tok
    ex_gc()

a11_df = pd.DataFrame(a11_rows)
a11_df.to_csv("/kaggle/working/a11_third_corpus_models.csv", index=False)

print("\n" + "=" * 78)
print("A11 SUMMARY")
print("=" * 78)
print(f"\n  {'model':<16}{'accuracy':>10}{'95% CI':>22}{'f1':>9}")
for _, _r in a11_df.iterrows():
    print(f"  {_r['model']:<16}{_r['acc']:>10.4f}"
          f"   [{_r['ci_low']:.4f}, {_r['ci_high']:.4f}]{_r['f1']:>9.4f}")
_cls = globals().get("a10b_win", {}).get("ceiling")
if _cls:
    print(f"\n  classical ceiling on the visible window: {_cls:.4f}")
    print(f"  best language model: {a11_df['acc'].max():.4f}  "
          f"(difference {a11_df['acc'].max() - _cls:+.4f})")
with open("/kaggle/working/a11_third_corpus_models.json", "w") as _f:
    json.dump({"corpus": globals().get("T_NAME", "third"),
               "recipe": {"epochs": a11_EPOCHS, "batch": a11_BS,
                          "grad_accum": a11_GRAD_ACC, "lr": a11_LR,
                          "weight_decay": a11_WD, "warmup": a11_WARMUP,
                          "clip": a11_CLIP, "seed": A11_SEED},
               "results": a11_rows}, _f, indent=2)
print(f"\n  Saved -> a11_third_corpus_models.csv / .json")
print(f"A11 completed in {(time.time() - a11_t0)/60:.1f} min")
