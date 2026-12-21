# Surrogate and model registry
import os, glob, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("=" * 72)
print("STEP 4 — surrogate and model registry")
print("=" * 72)

_t = time.time()
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
print(f"\n  surrogate fitted in {time.time() - _t:.1f}s")
print(f"  test accuracy: {accuracy_score(y_test, rf_model.predict(X_test)):.4f}  "
      f"(reference 0.9990)")

REG_BASES = {
    "Qwen2.5-0.5B": "/kaggle/input/models/qwen-lm/qwen2.5/transformers/0.5b-instruct/1",
    "Qwen2.5-1.5B": "/kaggle/input/models/qwen-lm/qwen2.5/transformers/1.5b-instruct/1",
    "LLaMA-3.2-1B": "/kaggle/input/models/metaresearch/llama-3.2/transformers/1b-instruct/1",
}
REG_WORK = "/kaggle/working"


def _reg_is_adapter(p):
    return os.path.isdir(p) and os.path.isfile(os.path.join(p, "adapter_config.json"))


def _reg_find(name, prefix=("lora_",)):
    """Locate a saved adapter directory for one model."""
    tag = name.replace(".", "-")
    for pre in prefix:
        exact = os.path.join(REG_WORK, f"{pre}{tag}")
        if _reg_is_adapter(exact):
            return exact
    for pre in prefix:
        for c in sorted(glob.glob(os.path.join(REG_WORK, f"{pre}*"))):
            if _reg_is_adapter(c) and tag in os.path.basename(c):
                return c
    return None


llm_results = {}
print(f"\n  {'model':<16}{'base':>8}{'adapter':>34}")
for _name, _base in REG_BASES.items():
    _ok = os.path.isfile(os.path.join(_base, "config.json"))
    _lora = _reg_find(_name)
    _entry = {"path": _base, "tok_path": _base}
    if _lora:
        _entry["lora_path"] = _lora
    llm_results[_name] = _entry
    print(f"  {_name:<16}{'found' if _ok else 'MISSING':>8}"
          f"{(os.path.basename(_lora) if _lora else '— none saved'):>34}")
    assert _ok, (f"base model missing for {_name}: {_base}. "
                 "Run runpod_setup.sh, which verifies these paths.")

reg_with_adapter = [n for n, v in llm_results.items() if "lora_path" in v]
print(f"\n  models with a saved adapter: {reg_with_adapter or 'none'}")
print("  Cells that train their own adapters (A21, A22) need no saved")
print("  adapter. Cell A23 evaluates the study's fine-tuned models and does:")
print("  the artefact check in the next step reports whether it can run.")
