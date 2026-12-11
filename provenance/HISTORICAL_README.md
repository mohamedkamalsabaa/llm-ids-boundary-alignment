# One Recipe, Two Outcomes: Representation Collisions and Adversarial Evasion in LLM Intrusion Detectors

Research implementation and archived results for the eight-page manuscript (version 36). See [RESULTS_INDEX.md](RESULTS_INDEX.md) for the claim-by-claim source map.

## Verify archived evidence (CPU)

```sh
pip install -r requirements-verify.txt
python verify_paper.py
python code/reproduce_rf.py
```

Plotting and figure-generation code is intentionally omitted; the underlying numerical evidence for all manuscript figures is retained. The verifier reads numerical records, saved input arrays, token/mask arrays, and prediction sets. It does not train neural models. Results printed by the verifier are derived checks, not new neural measurements.

## Reproduce the representation audit

The preserved split and evidence are in `representation_audit/results/`. `summarize_representation.py` recalculates input-group metrics. For original source CSV reconstruction, download the Kaggle N-BaIoT dataset (`mkashifn/nbaiot-dataset`) and compare the file digests with `source_manifest.json`. The audit scripts require the historical tokenizer snapshots separately; the two tokenizer download manifests identify their versions and SHA-256. Do not substitute other revisions. See [representation_audit/README.md](representation_audit/README.md).

## Experimental execution

`code/` contains the study's stateful notebook cells. `notebooks/` contains the original session workflows, including the matched serialization control, failure-set experiment and PGD audit. The code assumes Kaggle input/model paths and `/kaggle/working`; adjust local paths without changing experimental settings. See `ENVIRONMENT.md`. The original full main training notebook and some setup cells (notably the original CICIoT2023 loader) are not available. The A13/A16/A11 cells retain the QLoRA recipe and training procedure. The original archived model artifacts are fingerprinted in `results/artifact_provenance.json`; base weights, adapters, and tokenizer distributions are not redistributed in this package. Use authorized originals for inference. 

## Evidence scope

The first sweep has an archived outcome mapping in A18, but not its independent per-run CSV. The third-session six-seed repeat is now supported by the recovered A20 hardware-check CSV and matching preflight fingerprints. Historical five-sampling-seed RF outputs were not recovered; the manuscript summary is not a replacement for raw results. The original five-seed implementation is present in cell 5 (zero-based) of the session notebooks. `code/rf_sampling_check.py` is a replay helper using the same per-run seed for sampling, both stratified splits and the RF; it is not an executed five-seed result. Some historical probe sweeps start at 1e-5 rather than 1e-6; do not silently alter them. Absolute FGSM and token-count ablation have archived numeric results; original standalone generators were not recovered. The notebook helpers expose their core operations; no claim of byte-identical original generators is made. Neural training and inference were not rerun for this release.

The historical records retain their original measurement values. A16 reporting is corrected to distinguish a second mode from all-zero evasion; A27 now reports descriptive overlap without the obsolete independence-based significance calculation. Historical hypothesis records are preserved; use Table V's final registered-criterion interpretation. No new measurements are presented as original experiments.
