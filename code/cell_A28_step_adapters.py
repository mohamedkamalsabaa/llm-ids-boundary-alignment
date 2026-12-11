# Adapters: find the study's, and refuse to substitute for them
import os, gc, json, glob, time, shutil, hashlib, zipfile
import numpy as np
import torch

print("=" * 78)
print("STEP 9 — adapters")
print("=" * 78)

ALLOW_TRAIN = False  # True only if you accept a NEW artifact, not a correction
TRAIN_SEED  = 42
WORK        = globals().get("REG_WORK", "/kaggle/working")

PUBLISHED_SHA16 = {
    "Qwen2.5-0.5B": "9ddae893889f29af",
    "Qwen2.5-1.5B": "4cc9cd995d867794",
    "LLaMA-3.2-1B": "2b1c05042231a5f2",
}
DIRNAME = {n: "lora_" + n.replace(".", "-") for n in PUBLISHED_SHA16}


def _sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _is_adapter(p):
    return (os.path.isdir(p)
            and os.path.isfile(os.path.join(p, "adapter_config.json"))
            and os.path.isfile(os.path.join(p, "adapter_model.safetensors")))


# 9.1 Search, verify, and keep searching until verified
SEARCH_ROOTS = [WORK, ".", "/kaggle/input", "/kaggle/working", "/workspace",
                "/content", "/root", "/data", os.path.expanduser("~")]
STUDY_DIR = os.path.join(WORK, "study_adapters")  # Extraction target, kept
                                                   # Separate so nothing that is already there is lost


def _sha_of(p):
    return _sha16(os.path.join(p, "adapter_model.safetensors"))


def _verify(name, path):
    return _is_adapter(path) and _sha_of(path) == PUBLISHED_SHA16[name]


print("\n  searching for the study's adapters in:")
_roots = [r for r in dict.fromkeys(SEARCH_ROOTS) if os.path.isdir(r)]
for _r in _roots:
    print(f"    {_r}")

# Pass 1 — directories already on disk, accepted only if they verify
verified, rejected = {}, {}
for _name, _dir in DIRNAME.items():
    for _r in _roots:
        for _c in sorted(glob.glob(os.path.join(_r, "**", _dir), recursive=True)):
            if not _is_adapter(_c):
                continue
            if _verify(_name, _c):
                verified[_name] = _c
                break
            rejected.setdefault(_name, _sha_of(_c))
        if _name in verified:
            break

# Pass 2 — any model still unverified: look inside every archive in reach
_missing = [n for n in DIRNAME if n not in verified]
if _missing:
    _zips = []
    for _r in _roots:
        _zips += sorted(glob.glob(os.path.join(_r, "**", "*.zip"), recursive=True))
    _zips = sorted(set(_zips))
    print(f"\n  {len(_missing)} adapter(s) not verified on disk; "
          f"{len(_zips)} archive(s) in reach")
    for _z in _zips:
        if not _missing:
            break
        try:
            with zipfile.ZipFile(_z) as zf:
                _names = zf.namelist()
                for _name in list(_missing):
                    _members = [n for n in _names
                                if f"/{DIRNAME[_name]}/" in n
                                or n.startswith(f"{DIRNAME[_name]}/")]
                    if not any(n.endswith("adapter_model.safetensors")
                               for n in _members):
                        continue
                    _dest = os.path.join(STUDY_DIR, DIRNAME[_name])
                    os.makedirs(_dest, exist_ok=True)
                    for n in _members:
                        if n.endswith("/"):
                            continue
                        with zf.open(n) as src, open(
                                os.path.join(_dest, os.path.basename(n)), "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    if _verify(_name, _dest):
                        verified[_name] = _dest
                        _missing.remove(_name)
                        print(f"    {_name:<16} extracted and verified from "
                              f"{os.path.basename(_z)}")
                    else:
                        rejected.setdefault(_name, _sha_of(_dest)
                                            if _is_adapter(_dest) else "incomplete")
                        shutil.rmtree(_dest, ignore_errors=True)
                        print(f"    {_name:<16} found in "
                              f"{os.path.basename(_z)} but does not verify")
        except Exception as _e:
            print(f"    [skip] {os.path.basename(_z)}: {_e}")
    if not _zips:
        print("    no archive found in any search root")

# 9.2 Report
print(f"\n  {'model':<16}{'sha256[:16]':>18}{'published':>18}   status")
for _name in DIRNAME:
    if _name in verified:
        print(f"  {_name:<16}{PUBLISHED_SHA16[_name]:>18}"
              f"{PUBLISHED_SHA16[_name]:>18}   verified")
    elif _name in rejected:
        print(f"  {_name:<16}{rejected[_name]:>18}"
              f"{PUBLISHED_SHA16[_name]:>18}   DIFFERENT ARTEFACT")
    else:
        print(f"  {_name:<16}{'--':>18}{PUBLISHED_SHA16[_name]:>18}   NOT FOUND")
for _name, _p in verified.items():
    print(f"    {_name:<16} {_p}")
mismatched = [n for n in rejected if n not in verified]
found = dict(verified)

adapters_are_the_study_s = (len(verified) == len(DIRNAME))

if not adapters_are_the_study_s:
    print("\n  " + "-" * 74)
    print("  The study's adapters are not all present.")
    print("  " + "-" * 74)
    print("  WHAT TO DO — one of these, then re-run this cell:")
    print()
    print("  (a) Upload the study's results bundle -- 'working (7).zip' is the")
    print("      smaller one and carries the same adapters byte for byte, so")
    print("      prefer it over 'working (3).zip'. Put it anywhere under one of")
    print("      the roots listed above; this cell opens it and extracts the")
    print("      three adapter directories itself. On Kaggle: Add Input ->")
    print("      Upload -> Dataset. On RunPod or Jupyter: drag the file into")
    print("      the notebook's folder. Do not unzip or rename it.")
    print()
    print("  (b) Or copy these three directories from inside that bundle")
    print(f"      (they sit under working/ in it) into {WORK}:")
    for _n in DIRNAME:
        print(f"          {DIRNAME[_n]}/     ({_n})")
    if mismatched:
        print(f"\n  Present but different: {', '.join(mismatched)}.")
        print("  These are adapters from another training run. Because one recipe")
        print("  produces two classifiers, they may sit in the other outcome and a")
        print("  PGD table built on them cannot replace the published rows.")
    if not ALLOW_TRAIN:
        raise SystemExit(
            "Halting: ALLOW_TRAIN is False and the study's adapters were not "
            "found. Supply them, or set ALLOW_TRAIN = True to produce a NEW "
            "measurement on NEW artefacts and say so in the manuscript.")

for _name, _p in found.items():
    llm_results.setdefault(_name, {})
    llm_results[_name]["lora_path"] = _p

# 9.3 Training, only if explicitly allowed
_to_train = [n for n in DIRNAME if n not in found]
if _to_train:
    print(f"\n  [NEW ARTEFACT] training {_to_train} at seed {TRAIN_SEED}.")
    print("  The resulting table is a new measurement, not a correction.")
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer, BitsAndBytesConfig)
    from peft import (LoraConfig, get_peft_model, TaskType,
                      prepare_model_for_kbit_training)
    from torch.utils.data import Dataset
    from sklearn.metrics import accuracy_score, f1_score

    _qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_use_double_quant=True,
                               llm_int8_skip_modules=["score"])

    class _DS(Dataset):
        def __init__(self, X, y, tok):
            enc = tok(rows_to_prompts(X), truncation=True, max_length=128,
                      padding="max_length", return_tensors="pt")
            self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
            self.labels = torch.tensor(np.asarray(y), dtype=torch.long)
        def __len__(self): return len(self.labels)
        def __getitem__(self, i):
            return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                    "labels": self.labels[i]}

    def _metrics(p):
        pr = p.predictions.argmax(-1)
        return {"accuracy": round(accuracy_score(p.label_ids, pr), 4),
                "f1": round(f1_score(p.label_ids, pr, zero_division=0), 4)}

    for _name in _to_train:
        _path = llm_results[_name]["path"]
        _out  = os.path.join(WORK, DIRNAME[_name])
        print(f"\n{'-'*78}\n  training {_name}\n{'-'*78}")
        _t0 = time.time()
        torch.manual_seed(TRAIN_SEED); np.random.seed(TRAIN_SEED)
        _tok = AutoTokenizer.from_pretrained(_path, trust_remote_code=True)
        if _tok.pad_token is None:
            _tok.pad_token = _tok.eos_token
        _base = AutoModelForSequenceClassification.from_pretrained(
            _path, num_labels=2, quantization_config=_qcfg,
            device_map={"": globals().get("DEVICE_ID", 0)},
            ignore_mismatched_sizes=True, trust_remote_code=True)
        _base.config.pad_token_id = _tok.pad_token_id
        _base = prepare_model_for_kbit_training(_base)
        _model = get_peft_model(_base, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            modules_to_save=["score"], lora_dropout=0.05, bias="none"))
        _args = TrainingArguments(
            output_dir=os.path.join(WORK, f"tr_{_name[:6]}"),
            num_train_epochs=3, per_device_train_batch_size=8,
            gradient_accumulation_steps=4, per_device_eval_batch_size=32,
            learning_rate=2e-4, weight_decay=0.01, fp16=True,
            eval_strategy="epoch", save_strategy="no", logging_steps=30,
            report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
            warmup_steps=17, seed=TRAIN_SEED, data_seed=TRAIN_SEED,
            disable_tqdm=True)
        _tr = Trainer(model=_model, args=_args,
                      train_dataset=_DS(X_train, y_train, _tok),
                      eval_dataset=_DS(X_val, y_val, _tok),
                      compute_metrics=_metrics)
        _tr.train()
        _model.save_pretrained(_out)
        llm_results[_name]["lora_path"] = _out
        llm_results[_name]["train_seed"] = TRAIN_SEED
        print(f"  saved -> {_out}   [{(time.time()-_t0)/60:.1f} min]")
        del _model, _base, _tr, _tok
        torch.cuda.empty_cache(); gc.collect()

# 9.4 Clean accuracy against the reference session
REFERENCE_CLEAN_NF4 = {"Qwen2.5-0.5B": 0.9935, "Qwen2.5-1.5B": 0.9935,
                       "LLaMA-3.2-1B": 0.9990}
CLEAN_TOL = 0.0015  # Three samples of 2,000

print("\n" + "-" * 78)
print("CLEAN ACCURACY OF THE MODELS A28 WILL ATTACK")
print("-" * 78)
print(f"  {'model':<16}{'measured':>10}{'reference':>11}{'delta':>9}   note")
adapter_clean, clean_drift = {}, []
for _name in llm_results:
    _m, _t = ex_load_llm(llm_results[_name], "nf4")
    try:
        _p = ex_predict(_m, _t, np.asarray(X_test, dtype=np.float32),
                        rows_to_prompts)
        _acc = float((_p == np.asarray(y_test)).mean())
        adapter_clean[_name] = _acc
        _ref = REFERENCE_CLEAN_NF4.get(_name)
        if _ref is None or _name not in verified:
            print(f"  {_name:<16}{_acc:>10.4f}{'--':>11}{'--':>9}   new artefact")
        else:
            _d = _acc - _ref
            _ok = abs(_d) <= CLEAN_TOL
            if not _ok:
                clean_drift.append((_name, _acc, _ref))
            print(f"  {_name:<16}{_acc:>10.4f}{_ref:>11.4f}{_d:>+9.4f}   "
                  f"{'ok' if _ok else 'DRIFT'}")
    finally:
        del _m, _t
        ex_gc()

if clean_drift:
    print("\n  [REPORT] Clean predictions differ from the reference session by")
    print("           more than three samples although the adapter files are")
    print("           byte-identical. The difference is therefore in execution:")
    print("           GPU architecture, driver, or a different torch or")
    print("           bitsandbytes build. A28's internal comparison stays valid,")
    print("           but the table must name the hardware it was produced on.")
elif adapters_are_the_study_s:
    print("\n  Adapters are byte-identical to the study's and clean predictions")
    print("  match. Numbers produced here replace the published PGD rows.")

json.dump({"adapters_are_the_study_s": bool(adapters_are_the_study_s),
           "verified_sha16": {k: PUBLISHED_SHA16[k] for k in verified},
           "clean_accuracy": adapter_clean,
           "clean_drift": [list(x) for x in clean_drift],
           "lora_paths": {k: v.get("lora_path") for k, v in llm_results.items()}},
          open(os.path.join(WORK, "a28_adapters.json"), "w"), indent=2)
print("\n  recorded -> a28_adapters.json")
