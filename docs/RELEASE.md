# Reproduction guide

[Overview](../README.md) · [Paper outputs](../paper/README.md) · [Evidence map](../RESULTS_INDEX.md) · [Data terms](../DATA_LICENSES.md)

## 1. Check a clean copy

Extract the entire repository before running any command. Run commands from the directory containing `verify.py`. The reference CPU environment is Python 3.12 on Linux. Use an environment outside the repository to keep the working tree clean.

```sh
python -m venv ../ids-verify
source ../ids-verify/bin/activate
python -m pip install -r requirements-verify.txt
python verify.py --figures
```

On Windows PowerShell the activation command is `..\ids-verify\Scripts\Activate.ps1`. The dependencies in [requirements-verify.txt](../requirements-verify.txt) cover the CPU checks and plots. Training has its own [recorded environments](../ENVIRONMENT.md).

## 2. Interpret the output

| Stage | What it checks |
| --- | --- |
| `verify.py --integrity-only` | SHA-256 for each distributed file listed in the top-level manifest. The manifest excludes itself. |
| `verify_paper.py` | 113 historical checks, including split fingerprints and stored failure sets. Its internal Roman numerals refer to the historical manuscript. |
| `statistical_analysis/recompute_audit.py` | 48,973 checks on the follow-up archive, including 396 hash comparisons. The audit report identifies unavailable adapter files. |
| `statistical_analysis/weight_screen.py` | Permutation screen over 73 extracted statistics. See [weight evidence](WEIGHTS.md) for the limits of verification. |
| `verify_release.py` | Agreement of seven regenerated analysis CSVs, archived execution fingerprints and documented training groups. |
| `preprocessing_sensitivity/verify_sensitivity.py` | 14 result hashes and 5,016 comparisons across 228 ledger rows. |
| `paper/verify_evidence.py` | Seven supplementary tables, the 300-record group, split membership, seed outcomes and 616 dependent evaluations. |
| `paper/build_tables.py` | Machine-readable exports for Tables 1–6. |
| `paper/render_figures.py` | Optional rendering of Figures 1–3 from the recorded workflow and results. |

A successful run exits with code 0 and prints `Archived evidence verification completed.` The output directory is `reproduced/`. The audit records absent external weights in `adapter_archive_error` when no adapter archive is supplied. That field identifies the scope of the check. A failing assertion or checksum is a separate problem. Restore the original file from a clean archive before retrying.

## 3. Test the implementation

```sh
python tests/run_suite.py
```

The public CPU suite exercises the RF sampling helpers, saved splits and arrays, metric conventions, run index and mocked training orchestration. It includes the frozen follow-up tests. The byte-level test for the two historical adapters is skipped only when both weight files are absent. Configuration checks still run. With a partial or mismatched pair the original test fails. An unmodified public copy should report 30 passing tests and one skip.

## 4. Understand what would require additional inputs

- **Reconstructing inputs** requires the matching source CSVs and authorized tokenizer snapshots. Consult the [representation audit](../representation_audit/README.md) and [sensitivity study](../preprocessing_sensitivity/README.md).
- **Recalculating the RF sampling sweep** requires the full N-BaIoT corpus. The [fixed-split results](FIXED_SPLIT_EVIDENCE.md) address a separate question. See [RF documentation](RANDOM_FOREST.md).
- **Repeating model training** requires external model files and an appropriate GPU. See [training documentation](TRAINING.md). The public verifier never starts these jobs.

The reference figures use Matplotlib 3.10.8. PDF metadata and font rendering may vary between platforms. Use the included CSVs when comparing numerical results.
