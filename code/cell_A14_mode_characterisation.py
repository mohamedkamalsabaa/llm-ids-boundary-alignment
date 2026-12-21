# What distinguishes the two modes
import numpy as np, pandas as pd, torch, gc, json, time
from torch.utils.data import Dataset as _DS14
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score

print("=" * 78)
print("A14 — CHARACTERISING THE TWO MODES")
print("=" * 78)
a14_t0 = time.time()

# A14.0 Seeds taken from A13, not chosen
a14_src = pd.read_csv("/kaggle/working/a13_seed_distribution.csv") \
    if "a13_df" not in globals() else a13_df
a14_rob = a14_src[a14_src.robust].sort_values("seed")
a14_vul = a14_src[~a14_src.robust].sort_values("seed")
assert len(a14_rob) and len(a14_vul), "A13 did not produce both modes"
A14_SEED_ROBUST     = int(a14_rob["seed"].iloc[0])
A14_SEED_VULNERABLE = int(a14_vul["seed"].iloc[0])
A14_MODEL = globals().get("A13_MODEL", "LLaMA-3.2-1B")
A14_EPS   = globals().get("A13_EPS", 0.01)
print(f"\n  model: {A14_MODEL}")
print(f"  robust seed     {A14_SEED_ROBUST}  (lowest-numbered of "
      f"{len(a14_rob)} robust runs)")
print(f"  vulnerable seed {A14_SEED_VULNERABLE}  (lowest-numbered of "
      f"{len(a14_vul)} vulnerable runs)")

# A14.1 The comparison forest, on the visible window
a14_k = int(min(r["visible_min"] for r in e1_visibility.values())) \
        if "e1_visibility" in globals() else 7
a14_X, a14_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a14_rf = RandomForestClassifier(n_estimators=100, random_state=42,
                                n_jobs=-1).fit(X_train[:, :a14_k], y_train)
a14_scales, _ = ex_feature_scales(a14_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a14_grad = ex_rf_grad_sign_scaled(a14_X, rf_model, np.ones(a14_X.shape[1], bool),
                                  a14_scales, globals().get("e1_REL_DELTA", 1e-2))
a14_X_adv = ex_fgsm_scaled(a14_X, a14_grad, A14_EPS,
                           np.ones(a14_X.shape[1], bool),
                           a14_X.min(0), a14_X.max(0), a14_scales)
a14_rf_clean = a14_rf.predict(a14_X[:, :a14_k])
a14_rf_adv   = a14_rf.predict(a14_X_adv[:, :a14_k])
print(f"  forest on features[0:{a14_k}]: acc="
      f"{accuracy_score(a14_y, a14_rf_clean):.4f}  "
      f"flips under the shared attack={int((a14_rf_clean != a14_rf_adv).sum())}")


class A14Dataset(_DS14):
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


def a14_train(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
    _i = llm_results[A14_MODEL]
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
        output_dir=f"/kaggle/working/a14_tmp_{seed}",
        num_train_epochs=3, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, learning_rate=2e-4, weight_decay=0.01,
        fp16=True, eval_strategy="no", save_strategy="no", logging_steps=200,
        report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
        warmup_steps=17, seed=seed, data_seed=seed, disable_tqdm=True),
        train_dataset=A14Dataset(X_train, y_train, tok)).train()
    m.eval()
    return m, tok


def a14_logits(model, tok, X, batch=EX_BATCH_SIZE):
    """Logits rather than labels, so confidence can be compared where the predicted classes agree."""
    from torch.utils.data import TensorDataset, DataLoader
    enc = tok(rows_to_prompts(X), truncation=True, max_length=EX_MAX_LEN,
              padding="max_length", return_tensors="pt")
    out = []
    with torch.no_grad():
        for ids, msk in DataLoader(TensorDataset(enc["input_ids"],
                                                 enc["attention_mask"]),
                                   batch_size=batch):
            out.append(model(input_ids=ids.to(DEVICE),
                             attention_mask=msk.to(DEVICE)).logits.float().cpu())
    return torch.cat(out).numpy()


# A14.2 Train one adapter per mode and measure
a14_state, a14_rows = {}, []
for _tag, _seed in (("robust", A14_SEED_ROBUST),
                    ("vulnerable", A14_SEED_VULNERABLE)):
    print("\n" + "-" * 78)
    print(f"{_tag} mode  (seed {_seed})")
    print("-" * 78)
    _t = time.time()
    _m, _tk = a14_train(_seed)
    _lc = a14_logits(_m, _tk, a14_X)
    _la = a14_logits(_m, _tk, a14_X_adv)
    del _m, _tk; ex_gc()

    _pc, _pa = _lc.argmax(1), _la.argmax(1)
    _margin  = np.abs(_lc[:, 1] - _lc[:, 0])
    a14_state[_tag] = {"pc": _pc, "pa": _pa, "margin": _margin, "seed": _seed}

    _acc = float(accuracy_score(a14_y, _pc))
    _ev  = ex_asr_by_class(a14_y, _pc, _pa)["evasion_asr"]
    _agr_c = float((_pc == a14_rf_clean).mean())
    _kap_c = float(cohen_kappa_score(_pc, a14_rf_clean))
    _agr_a = float((_pa == a14_rf_adv).mean())
    _mf, _sf = _pc != _pa, a14_rf_clean != a14_rf_adv
    _u = int(np.logical_or(_mf, _sf).sum())
    _jac = int(np.logical_and(_mf, _sf).sum()) / _u if _u else float("nan")

    a14_rows.append({"mode": _tag, "seed": _seed, "clean_acc": _acc,
                     "evasion": _ev, "agreement_rf_clean": _agr_c,
                     "kappa_rf_clean": _kap_c, "agreement_rf_adv": _agr_a,
                     "jaccard_with_rf": _jac,
                     "model_flips": int(_mf.sum()),
                     "margin_mean": float(_margin.mean()),
                     "margin_median": float(np.median(_margin)),
                     "minutes": (time.time() - _t) / 60})
    print(f"  clean acc={_acc:.4f}   evasion={_ev:.4f}   flips={int(_mf.sum())}")
    print(f"  vs forest: agreement clean={_agr_c:.4f} (kappa {_kap_c:.4f})  "
          f"adversarial={_agr_a:.4f}  Jaccard={_jac:.4f}")
    print(f"  decision margin: mean={_margin.mean():.3f}  "
          f"median={np.median(_margin):.3f}")

a14_df = pd.DataFrame(a14_rows)
a14_df.to_csv("/kaggle/working/a14_mode_characterisation.csv", index=False)

# A14.3 The two modes against each other
print("\n" + "=" * 78)
print("A14.3  THE TWO MODES COMPARED")
print("=" * 78)
_r, _v = a14_state["robust"], a14_state["vulnerable"]
_agr_modes = float((_r["pc"] == _v["pc"]).mean())
_kap_modes = float(cohen_kappa_score(_r["pc"], _v["pc"]))
_dis = int((_r["pc"] != _v["pc"]).sum())
print(f"\n  clean-input agreement between the modes: {_agr_modes:.4f} "
      f"(kappa {_kap_modes:.4f}); they differ on {_dis} of {len(a14_y)} samples")
print(f"  margin: robust mean={_r['margin'].mean():.3f}   "
      f"vulnerable mean={_v['margin'].mean():.3f}")

# Where the forest flips, what does each mode do?
_sf = a14_rf_clean != a14_rf_adv
print(f"\n  On the {int(_sf.sum())} samples the forest itself flips:")
for _tag in ("robust", "vulnerable"):
    _s = a14_state[_tag]
    _co = int((_s["pc"][_sf] == a14_rf_clean[_sf]).sum())
    _fl = int((_s["pc"][_sf] != _s["pa"][_sf]).sum())
    print(f"    {_tag:<11} agrees with the forest's clean label on {_co}/"
          f"{int(_sf.sum())}, and itself flips {_fl}")
    print(f"                 margin on those samples: "
          f"{_s['margin'][_sf].mean():.3f} "
          f"(elsewhere {_s['margin'][~_sf].mean():.3f})")

print("\n" + "=" * 78)
print("READING")
print("=" * 78)
_rr = a14_df[a14_df["mode"] == "robust"].iloc[0]
_vv = a14_df[a14_df["mode"] == "vulnerable"].iloc[0]
_gap_clean = abs(_rr["agreement_rf_clean"] - _vv["agreement_rf_clean"])
if _gap_clean < 0.01:
    print("  The two modes agree with the forest almost equally on clean")
    print("  inputs but respond differently under perturbation. They share a")
    print("  decision boundary and differ in its local geometry, which is why")
    print("  no clean metric distinguishes them — the difference does not exist")
    print("  on the clean data distribution at all.")
    _acct = "shared boundary, different local geometry"
else:
    print("  The modes differ in what they predict on clean inputs as well as")
    print("  under attack, so fine-tuning has converged on materially different")
    print("  functions. Clean accuracy is equal because both reach the ceiling,")
    print("  not because the functions coincide.")
    _acct = "different functions of equal accuracy"
print(f"\n  account: {_acct}")
print("  Formed after seeing A13 and tested on one adapter per mode; it is a")
print("  hypothesis, and a confirmatory test would fix it in advance and")
print("  measure several adapters from each mode.")

with open("/kaggle/working/a14_mode_characterisation.json", "w") as _f:
    json.dump({"model": A14_MODEL, "seeds": {"robust": A14_SEED_ROBUST,
                                             "vulnerable": A14_SEED_VULNERABLE},
               "window": a14_k, "rows": a14_rows,
               "agreement_between_modes": _agr_modes,
               "kappa_between_modes": _kap_modes,
               "account": _acct, "status": "exploratory"}, _f, indent=2)
print(f"\n  Saved -> a14_mode_characterisation.csv / .json")
print(f"A14 completed in {(time.time() - a14_t0)/60:.1f} min")
