# One Recipe, Two Outcomes

**Auditing Representation Collisions and Adversarial Evasion in LLM Intrusion Detectors**

Mohamed Sabaa, Noureddine Lasla, and Abdullah Khanfor

Research artifact accompanying the manuscript prepared for *Computer Networks*.
The study audits robustness evaluation rather than proposing a new intrusion
detector. It examines training-run variability, effective-input collisions,
representation-disjoint training, and attack construction.

## Quick start

Create an isolated Python environment (Python 3.12 or 3.13), then run:

```sh
python -m pip install -r requirements-verify.txt
python verify.py
```

This verifies release checksums, checks the historical numerical records,
recomputes the follow-up metrics from stored predictions and token arrays,
repeats the weight-statistic permutation screen, and compares seven regenerated
CSV tables with the archived results. Outputs are written to `reproduced/`.
No GPU, model download, or raw adapter weights are required.

For integrity checks alone:

```sh
python verify.py --integrity-only
```

## Reproduction

| Task | Instructions |
| --- | --- |
| Verify numerical evidence | `python verify.py` |
| Repeat RF reference calculations | [RF experiments](docs/RANDOM_FOREST.md) |
| Reconstruct representations and source provenance | [Representation audit](representation_audit/README.md) |
| Repeat the 42 follow-up trainings | [Training and inference](docs/TRAINING.md) |
| Locate evidence for each manuscript result | [Results index](RESULTS_INDEX.md), [run-level evidence index](RUN_EVIDENCE_INDEX.csv) |
| Inspect pre-specified tests and limitations | [Supporting material](supporting_material/) |

## Repository structure

```text
code/                     Historical experiment cells and RF replay scripts
notebooks/                Original notebook workflows
followup_experiments/      Frozen RTX 4090 execution package and inputs
representation_audit/      Source-row and effective-input reconstruction
results/                   Recorded numerical evidence and predictions
statistical_analysis/      CPU analysis and weight-statistic screening
supporting_material/       Supplementary analyses and revision records
provenance/                Historical source records and checksums
docs/                      Reproduction instructions
verify.py                  Release verification entry point
```

## Data and models

The study uses N-BaIoT, CICIoT2023, and RT-IoT2022. The representation audit
contains sampled/derived arrays and source fingerprints; obtain full source
datasets and authorized model snapshots separately when repeating preprocessing
or training. See [ENVIRONMENT.md](ENVIRONMENT.md) for recorded software and
hardware versions.

The follow-up package retains its original execution manifest. Original
notebooks, experimental source files, and frozen protocol records are
preserved for provenance rather than reformatted retrospectively. The two
historical adapter binaries and the 42 follow-up weight binaries are not
distributed here. Stored predictions and extracted weight statistics support
CPU verification; this is distinct from fresh neural inference.

## Evaluation scope

The central observations concern the specified representation and attack
protocols. Row-level and effective-input rates describe different aspects of
failure. Zero conditional evasion is not a guarantee of robust detection.
The fixed-split RF replay is distinct from the historical five-sampling-seed
sweep. Optional feature-order and device-holdout training plans are not
reported as completed experiments.

See [weight verification](WEIGHT_VERIFICATION_UPDATE.md) and
[historical evidence](provenance/HISTORICAL_RESULTS_INDEX.md) for the
provenance and verification boundaries.

## Citation and license

If you use this artifact, please cite the accompanying manuscript using
[CITATION.cff](CITATION.cff). The manuscript is prepared for submission; no
publication DOI has been assigned here.

The code is distributed under the existing [MIT license](LICENSE).
Third-party datasets and model files remain subject to their original terms.
Figure-generation code is not included; the numerical evidence is retained.

## Three-corpus preprocessing sensitivity audit

See [the audit README](preprocessing_sensitivity/README.md) for the executed notebook, results and provenance. `python preprocessing_sensitivity/verify_sensitivity.py` recomputes the archived group-level metrics without a GPU. The independently sampled CICIoT2023 and RT-IoT2022 splits are not the original model-training splits. Review third-party data redistribution permissions before making this package public.
