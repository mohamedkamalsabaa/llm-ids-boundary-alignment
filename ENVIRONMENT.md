# Reproducibility Environment

The historical sessions described below used the recorded **NVIDIA GeForce RTX 5090** environment. The later follow-up uses RTX 4090, documented separately below.

Recorded software/hardware environment:

```text
Python           3.12.3
PyTorch          2.8.0+cu128
Transformers     5.17.0
PEFT             0.21.0
bitsandbytes     0.50.2
scikit-learn     1.9.1
NumPy            2.1.2
pandas           3.0.6
SciPy            1.18.1
GPU              NVIDIA GeForce RTX 5090
GPU memory       33.7 GB
Compute cap.     12.0
CUDA             12.8
cuDNN            91002
Driver           570.211.01 / 580.178.04 (session-dependent)
```

Each retained historical session directory contains its supplied environment JSON.
The supplied A13 records contain the same six zero-evasion seed assignments; copies from working (1)/(2) differ from working (3) only in runtime. The first-sweep assignments are recorded in A18; the environment logs alone do not establish independent training runs.

## Cross-session input fingerprints

```text
X_test              a5f2745684f50472
y_test              d99777cae527bd90
X_train             699c5d00e266c700
adv                 00ff43126b8a80ac
rel_delta           1e-05
surrogate_evasion   0.30060120240480964
attack_identical    true
```

## Adapter fingerprints

SHA-256 prefixes of `adapter_model.safetensors`:

```text
Qwen2.5-0.5B   9ddae893889f29af
Qwen2.5-1.5B   4cc9cd995d867794
LLaMA-3.2-1B   2b1c05042231a5f2
```

The adapter binaries are not bundled in this repository. Full hashes and archive member names are in `results/artifact_provenance.json`. The audit-specific environment is recorded in `representation_audit/requirements-audit.txt` and `representation_audit/results/analysis_runtime.json`.

## Follow-up environment (separate from the historical archive)

The opening environment describes the historical sessions only. The completed 42 new runs used the RTX 4090 environment recorded in `results/followup/runtime_4090.json`. The base model and execution-package hashes are recorded there. Use `followup_experiments/requirements-4090.txt` after installing PyTorch 2.8.0+cu128. No claim of bitwise reproducibility across GPU/driver sessions is made.
