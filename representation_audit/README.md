# Representation and provenance audit

The files in `results/` are the recovered audit evidence, including the fingerprint-verified processed split, source-row provenance, input IDs/masks, original-format prompt hashes, pre-float32 values and RF reconstructed predictions. The full dataset and tokenizer binaries are not included. Tokenizer download manifests identify the exact Kaggle snapshots and digests. The dataset and model licenses remain those of their original providers.

From repository root:

```sh
python representation_audit/summarize_representation.py --audit-results representation_audit/results --output reproduced_metrics.json
python verify_paper.py
```

For a fresh audit, install `representation_audit/requirements-audit.txt`, obtain authorized tokenizer snapshots in `representation_audit/tokenizers/{LLaMA-3.2-1B,Qwen2.5-0.5B,Qwen2.5-1.5B}` and verify their hashes. Use an external output folder:

```sh
python representation_audit/reconstruct_split.py --data /path/to/nbaiot --repo . --out reproduced/audit
python representation_audit/analyze_samples.py --repo . --out reproduced/audit --tokenizers representation_audit/tokenizers
python representation_audit/check_source_precision.py --data /path/to/nbaiot --out reproduced/audit
python representation_audit/reconstruct_attacks.py --repo . --out reproduced/audit --tokenizers representation_audit/tokenizers
```

The RF reconstruction is independent CPU verification; it is not new LLaMA inference. The archived `verification.json` records verification against the original pre-merge code archive, not a hash of this merged release. `verify_paper.py` independently checks the retained arrays and original split fingerprints against the historical preflight record.
