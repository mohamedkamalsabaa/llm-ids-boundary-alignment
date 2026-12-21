# Weight-space signatures of the robustness mode
import numpy as np, pandas as pd, torch, gc, os, json, re, time, math, itertools
from torch.utils.data import Dataset as _DS17
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import (LoraConfig, get_peft_model, TaskType,
                  prepare_model_for_kbit_training)
from sklearn.metrics import accuracy_score

print("=" * 78)
print("A17 — WEIGHT-SPACE SIGNATURES OF THE ROBUSTNESS MODE  [pre-registered]")
print("=" * 78)
a17_t0 = time.time()

A17_MODEL = globals().get("A13_MODEL", "LLaMA-3.2-1B")
A17_SEEDS = globals().get("A13_SEEDS",
                          [42, 2024, 31337, 7, 123, 555, 999, 1337, 20250, 88])
A17_EPS   = globals().get("A13_EPS", 0.01)
A17_ROBUST_THRESHOLD = globals().get("A13_ROBUST_THRESHOLD", 0.02)
A17_SAVE_ADAPTERS = True
A17_N_PERM = 20000

# A17.0 Record the prediction before training
a17_pred = {
    "status": "pre-registered, written before any training in this cell",
    "hypothesis": ("at least one weight-space feature separates robust from "
                   "vulnerable adapters completely"),
    "primary_statistic": "complete separation of the two modes by a single feature",
    "multiple_comparisons": ("permutation family-wise p-value over all features; "
                             "per-feature null probability of directed separation "
                             "is 1/C(n_r+n_v, n_r)"),
    "falsifier": ("every feature's ranges overlap, or the family-wise p-value "
                  "exceeds 0.05"),
    "feature_families": ["update magnitude (dimension-normalised Frobenius)",
                         "spectral concentration (entropy, participation ratio)",
                         "factor asymmetry (log ||B||/||A||)",
                         "classification head (trained in full, not low-rank)"],
    "scope_limits": {
        "no_mlp_modules": ("adapters target attention projections only, so the "
                           "MLP-concentration features of arXiv 2605.30189 have "
                           "no counterpart and are untested here"),
        "head_trained_in_full": ("the classification head is not low-rank; its "
                                 "features form a separate family with no "
                                 "counterpart in the cited work")},
    "model": A17_MODEL, "seeds": A17_SEEDS, "eps": A17_EPS,
    "robust_threshold": A17_ROBUST_THRESHOLD,
    "prior_result": {"source": "A13/A15",
                     "screened_and_failed": ["clean accuracy", "final loss",
                                             "minimum loss", "mean last-3 loss",
                                             "count loss < 1e-4",
                                             "global adapter norm",
                                             "mean decision margin"]},
}
with open("/kaggle/working/a17_prediction.json", "w") as _f:
    json.dump(a17_pred, _f, indent=2)
print("\n  prediction written to a17_prediction.json before training begins")
print(f"  falsifier: {a17_pred['falsifier']}")


# A17.1 Weight-space feature extraction
_A17_NAME = re.compile(r"^(?P<mod>.*?)\.lora_(?P<side>A|B)\.")


def a17_module_features(model):
    """Per-module statistics of the effective low-rank update, plus the head."""
    factors, head = {}, {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        m = _A17_NAME.match(name)
        if m:
            factors.setdefault(m.group("mod"), {})[m.group("side")] = param.detach()
        elif "modules_to_save" in name:
            head[name] = param.detach()

    rows = []
    for mod, sides in sorted(factors.items()):
        if "A" not in sides or "B" not in sides:
            continue  # Incomplete pair: skip rather than guess
        A = sides["A"].float()  # (r, d_in)
        B = sides["B"].float()  # (d_out, r)
        dW = B @ A
        d_out, d_in = dW.shape
        fro = torch.linalg.norm(dW, "fro").item()
        sv = torch.linalg.svdvals(dW)
        sv = sv[sv > 1e-12]
        if len(sv):
            p2 = (sv ** 2) / (sv ** 2).sum()
            entropy = float(-(p2 * torch.log(p2 + 1e-12)).sum())
            pr = float(((sv ** 2).sum() ** 2) / ((sv ** 4).sum() + 1e-30))
            top_ratio = float(sv[0] / (sv.sum() + 1e-30))
        else:
            entropy = pr = top_ratio = float("nan")
        nA = torch.linalg.norm(A, "fro").item()
        nB = torch.linalg.norm(B, "fro").item()
        rows.append({
            "module": mod,
            "proj": mod.split(".")[-1],
            "frobN": fro / math.sqrt(d_in * d_out),
            "entropy": entropy,
            "pr": pr,
            "top_sv_share": top_ratio,
            "asym": math.log((nB + 1e-30) / (nA + 1e-30)),
            "eff_rank": int(len(sv)),
        })

    head_fro = float(sum(torch.linalg.norm(v.float(), "fro").item() ** 2
                         for v in head.values()) ** 0.5)
    head_n = int(sum(v.numel() for v in head.values()))
    head_stats = {"head_frob": head_fro,
                  "head_frobN": head_fro / math.sqrt(head_n) if head_n else float("nan"),
                  "head_n_params": head_n}
    # For a two-class head the row difference is the decision direction; its norm is the natural
    for _n, _v in head.items():
        W = _v.float()
        if W.dim() == 2 and W.shape[0] == 2:
            head_stats["head_row_gap"] = float(torch.linalg.norm(W[1] - W[0]).item())
            head_stats["head_row_norm_ratio"] = float(
                (torch.linalg.norm(W[1]) / (torch.linalg.norm(W[0]) + 1e-30)).item())
            head_stats["head_cosine"] = float(torch.nn.functional.cosine_similarity(
                W[0].unsqueeze(0), W[1].unsqueeze(0)).item())
            break
    return pd.DataFrame(rows), head_stats


def a17_aggregate(df_mod, head_stats):
    """Reduce per-module statistics to per-adapter scalars."""
    out = dict(head_stats)
    for col in ("frobN", "entropy", "pr", "top_sv_share", "asym"):
        v = df_mod[col].astype(float).values
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue  # Column entirely non-finite
        out[f"global_{col}_mean"] = float(v.mean())
        out[f"global_{col}_std"]  = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out[f"global_{col}_max"]  = float(v.max())
        out[f"global_{col}_min"]  = float(v.min())
    for proj in sorted(df_mod["proj"].unique()):
        s = df_mod[df_mod["proj"] == proj]
        out[f"{proj}_frobN_mean"]   = float(s["frobN"].mean())
        out[f"{proj}_entropy_mean"] = float(s["entropy"].mean())
    # Depth split: the cited work localizes its effect to mid-to-late layers, so the same split
    layer = df_mod["module"].str.extract(r"layers\.(\d+)\.")[0].astype(float)
    if layer.notna().any():
        mid = layer.median()
        early = df_mod[layer <= mid]["frobN"].astype(float)
        late  = df_mod[layer >  mid]["frobN"].astype(float)
        if len(early) and len(late):
            out["early_late_frobN_ratio"] = float(early.mean() / (late.mean() + 1e-30))
    out["n_modules"] = int(len(df_mod))
    return out


# A17.2 Fixed attack, identical to A13
a17_X, a17_y = np.asarray(X_test, np.float32), np.asarray(y_test)
a17_scales, _ = ex_feature_scales(a17_X, mode=globals().get("EX_SCALE_MODE", "prop"))
a17_mask = np.ones(a17_X.shape[1], dtype=bool)
a17_grad = ex_rf_grad_sign_scaled(a17_X, rf_model, a17_mask, a17_scales,
                                  globals().get("e1_REL_DELTA", 1e-2))
a17_X_adv = ex_fgsm_scaled(a17_X, a17_grad, A17_EPS, a17_mask,
                           a17_X.min(0), a17_X.max(0), a17_scales)
print(f"  attack fixed; surrogate evasion = "
      f"{ex_asr_by_class(a17_y, rf_model.predict(a17_X), rf_model.predict(a17_X_adv))['evasion_asr']:.4f}")


class A17Dataset(_DS17):
    def __init__(self, X, y, tok, max_len=EX_MAX_LEN):
        enc = tok(rows_to_prompts(X), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


# A17.3 Sweep
a17_rows, a17_modules = [], {}
_info = llm_results[A17_MODEL]
for _i, _seed in enumerate(A17_SEEDS, 1):
    _t = time.time()
    print("\n" + "-" * 78)
    print(f"[{_i}/{len(A17_SEEDS)}]  seed {_seed}")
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
    _m = get_peft_model(_base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        modules_to_save=["score"], lora_dropout=0.05, bias="none"))
    Trainer(model=_m, args=TrainingArguments(
        output_dir=f"/kaggle/working/a17_tmp_{_seed}",
        num_train_epochs=3, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, learning_rate=2e-4, weight_decay=0.01,
        fp16=True, eval_strategy="no", save_strategy="no", logging_steps=400,
        report_to="none", dataloader_num_workers=2, max_grad_norm=0.3,
        warmup_steps=17, seed=_seed, data_seed=_seed, disable_tqdm=True),
        train_dataset=A17Dataset(X_train, y_train, _tok)).train()
    _m.eval()

    _df_mod, _head = a17_module_features(_m)
    _feat = a17_aggregate(_df_mod, _head)
    a17_modules[_seed] = _df_mod.assign(seed=_seed)

    _pc = ex_predict(_m, _tok, a17_X,     rows_to_prompts)
    _pa = ex_predict(_m, _tok, a17_X_adv, rows_to_prompts)
    _ev = ex_asr_by_class(a17_y, _pc, _pa)["evasion_asr"]
    if A17_SAVE_ADAPTERS:
        _out = f"/kaggle/working/a17_adapter_seed{_seed}"
        _m.save_pretrained(_out)
    del _m, _base, _tok; ex_gc()

    _feat.update({"seed": _seed,
                  "clean_acc": float(accuracy_score(a17_y, _pc)),
                  "evasion": _ev,
                  "robust": bool(_ev < A17_ROBUST_THRESHOLD),
                  "minutes": (time.time() - _t) / 60})
    a17_rows.append(_feat)
    print(f"  modules adapted: {_feat['n_modules']}  "
          f"head parameters: {_feat['head_n_params']:,}")
    print(f"  clean acc={_feat['clean_acc']:.4f}  evasion={_ev:.4f}  "
          f"{'ROBUST' if _feat['robust'] else 'vulnerable'}  "
          f"({(time.time()-_t)/60:.1f} min)")

a17_df = pd.DataFrame(a17_rows)
a17_df.to_csv("/kaggle/working/a17_weight_features.csv", index=False)
pd.concat(a17_modules.values(), ignore_index=True).to_csv(
    "/kaggle/working/a17_module_level.csv", index=False)

# A17.4 The pre-registered test
print("\n" + "=" * 78)
print("A17 RESULT")
print("=" * 78)

a17_feats = [c for c in a17_df.columns
             if c not in ("seed", "clean_acc", "evasion", "robust", "minutes",
                          "n_modules", "head_n_params")
             and pd.api.types.is_numeric_dtype(a17_df[c])
             and a17_df[c].notna().all()
             and a17_df[c].nunique() > 1]
_rob_mask = a17_df["robust"].values
n_r, n_v = int(_rob_mask.sum()), int((~_rob_mask).sum())
print(f"\n  adapters: {n_r} robust, {n_v} vulnerable")
print(f"  features tested: {len(a17_feats)}")

if n_r == 0 or n_v == 0:
    a17_verdict = "not testable (only one mode occurred)"
    a17_sep, a17_p = [], float("nan")
    print(f"\n  {a17_verdict}")
else:
    def _separates(values, mask):
        a, b = values[mask], values[~mask]
        return (a.min() > b.max()) or (b.min() > a.max())

    a17_sep, a17_stats = [], []
    for _c in a17_feats:
        _v = a17_df[_c].astype(float).values
        _a, _b = _v[_rob_mask], _v[~_rob_mask]
        _s = _separates(_v, _rob_mask)
        _gap = (_a.min() - _b.max()) if _a.min() > _b.max() else \
               (_b.min() - _a.max()) if _b.min() > _a.max() else 0.0
        a17_stats.append({"feature": _c, "robust_mean": float(_a.mean()),
                          "vulnerable_mean": float(_b.mean()),
                          "robust_range": [float(_a.min()), float(_a.max())],
                          "vulnerable_range": [float(_b.min()), float(_b.max())],
                          "separates": bool(_s), "gap": float(_gap)})
        if _s:
            a17_sep.append(_c)

    _n_null = len(a17_feats) * 2.0 / math.comb(n_r + n_v, n_r)
    print(f"\n  features separating completely: {len(a17_sep)}")
    print(f"  expected under the null if features were independent: {_n_null:.2f}")

    # Permutation family-wise test: features are correlated, so the number of separating features
    _rng = np.random.RandomState(0)
    _M = a17_df[a17_feats].astype(float).values
    _null = np.empty(A17_N_PERM, dtype=int)
    for _k in range(A17_N_PERM):
        _perm = np.zeros(len(a17_df), dtype=bool)
        _perm[_rng.choice(len(a17_df), n_r, replace=False)] = True
        _null[_k] = sum(_separates(_M[:, _j], _perm) for _j in range(_M.shape[1]))
    a17_p = float((_null >= len(a17_sep)).mean())
    print(f"  permutation family-wise p-value: {a17_p:.4f} "
          f"({A17_N_PERM} relabellings; null median {np.median(_null):.0f}, "
          f"95th percentile {np.percentile(_null, 95):.0f})")

    print(f"\n  {'feature':<30}{'robust range':>26}{'vulnerable range':>26}{'sep':>6}")
    for _s in sorted(a17_stats, key=lambda d: (-d["separates"], d["feature"])):
        _rr = f"[{_s['robust_range'][0]:.4g}, {_s['robust_range'][1]:.4g}]"
        _vr = f"[{_s['vulnerable_range'][0]:.4g}, {_s['vulnerable_range'][1]:.4g}]"
        print(f"  {_s['feature']:<30}{_rr:>26}{_vr:>26}"
              f"{'YES' if _s['separates'] else '-':>6}")

    if a17_sep and a17_p < 0.05:
        a17_verdict = "H1 supported"
        print(f"\n  {a17_verdict}: {a17_sep} separate the modes, and the number")
        print("  separating exceeds what random relabelling produces. A weight-space")
        print("  diagnostic is available before the attack is run. It must be")
        print("  validated on seeds outside this set before being relied upon.")
    elif a17_sep:
        a17_verdict = "inconclusive"
        print(f"\n  {a17_verdict}: {len(a17_sep)} feature(s) separate, but random")
        print(f"  relabelling produces as many with probability {a17_p:.3f}. With")
        print(f"  {n_r} and {n_v} adapters a separating feature is not by itself")
        print("  evidence; report the candidates and test them on fresh seeds.")
    else:
        a17_verdict = "H1 falsified"
        print(f"\n  {a17_verdict}: no feature separates the modes.")
        print("  Combined with the seven quantities screened in A13 and A15, this")
        print("  extends the set of failed indicators from a single global norm to")
        print(f"  {len(a17_feats)} weight-space statistics spanning update magnitude,")
        print("  spectral concentration, factor asymmetry and the classification")
        print("  head. The battery that separates data-poisoned from clean adapters")
        print("  in arXiv 2605.30189 does not distinguish the robustness mode here.")
        print("  The two properties are not both legible in weight space.")

print("\n  Scope limits recorded in the prediction file and repeated here:")
print("  * These adapters target attention projections only, so the MLP features")
print("    that carry the cited battery's strongest signal have no counterpart")
print("    and are untested rather than refuted.")
print("  * The classification head is trained in full; its features are reported")
print("    separately and have no counterpart in the cited work.")


with open("/kaggle/working/a17_result.json", "w") as _f:
    json.dump({"prediction": a17_pred, "verdict": a17_verdict,
               "n_features": len(a17_feats),
               "separating_features": a17_sep,
               "permutation_p": a17_p,
               "per_feature": a17_stats if n_r and n_v else [],
               "rows": a17_rows}, _f, indent=2, default=float)
print(f"\n  Saved -> a17_weight_features.csv, a17_module_level.csv")
print(f"           a17_result.json, a17_prediction.json,")
if A17_SAVE_ADAPTERS:
    print("           adapters a17_adapter_seed*")
print(f"A17 completed in {(time.time() - a17_t0)/60:.1f} min")
