# When Robustness Metrics Mislead
## Auditing the Evaluation of LLM-Based Intrusion Detection Systems

**Mohamed Sabaa · Noureddine Lasla · Abdullah Khanfor**

[Tables and figures](paper/README.md) · [Evidence index](RESULTS_INDEX.md) · [Reproduction guide](docs/RELEASE.md) · [Data licenses](DATA_LICENSES.md) · [Citation](CITATION.cff)

Which detector still recognizes more malicious traffic under attack? On the fixed N-BaIoT test set, the representation-disjoint models have zero mean conditional attack success rate (ASR) and 69.75% mean attacked recall. The reference models have higher mean ASR (9.018%) and higher mean attacked recall (90.80%). The 300 malicious records that the disjoint models already miss before attack never enter their ASR denominator.

The [measurement checklist and evidence map for Table 7](paper/measurement_audit.md) explains how to trace each observation to the archived inputs, eligibility counts and predictions.

![Study design showing the three datasets, classifiers, input and transfer checks, and interpretation of the observed failures](paper/figures/workflow.png)

## Verify the evidence

Use Python 3.12 in a clean environment. From the repository root, run

```sh
python -m pip install -r requirements-verify.txt
python verify.py --figures
```

The verifier runs on CPU with the included files. Once the dependencies are installed, it needs no network connection, API key, GPU or model download. It checks the release manifest, recomputes metrics from stored predictions, verifies the statistical analyses and rebuilds the [six numerical tables and three figures](paper/README.md) under `reproduced/`. The archived evidence stays unchanged.

| Task | Command |
| --- | --- |
| Verify file integrity with the Python standard library | `python verify.py --integrity-only` |
| Verify results and rebuild Tables 1–6 | `python verify.py` |
| Generate only the figures | `python paper/render_figures.py` |
| Run the CPU test suite | `python tests/run_suite.py` |

## Repeated stratified splits

The [split sensitivity supplement](split_audit/README.md) covers the additional analysis in Sections 2.3 and 3.3. Run `python split_audit/verify_splits.py` separately to check the reported contrasts against archived membership arrays.

## Main findings

| Question | Observation | Source |
| --- | --- | --- |
| How concentrated was evasion? | Under the nonzero reference outcome, 300 of 998 detected malicious records evaded. They represent 1 of 699 eligible clean input groups. | [Row provenance](representation_audit/results/vulnerable_300_rows.csv) · [Run metrics](results/followup/analysis/per_run_attack_metrics.csv) |
| What did the evaluation change? | In 304 of 460 evaluations with zero evasion, no eligible input changed. The 616 evaluations share models and records. | [Input changes](paper/evidence/eligible_input_change_counts.csv) |
| What happened after removing overlap? | All ten representation-disjoint models missed the shared group before perturbation. Mean malicious recall was 69.75% before and after perturbation. | [Table 5](paper/tables/table_05_detection.csv) |
| Were outcomes stable across runs? | The three reference sweeps yielded 6, 4 and 3 nonzero runs out of ten. The same seed could yield different outcomes across sessions. | [Figure 2](paper/figures/figure_2.pdf) · [Margins](paper/evidence/third_sweep_reference_margins.csv) |

The fixed-split results describe a particular representation and feature-space evaluation. They do not establish the prevalence of these outcomes across networks, the cause of training variability or packet-level feasibility. The [preprocessing audit](preprocessing_sensitivity/README.md) separately examines three corpora and two tokenizer families.

## Repository guide

| Research task | Start here |
| --- | --- |
| Trace a manuscript claim to its inputs and outputs | [Evidence index](RESULTS_INDEX.md) and [44-adapter inventory](RUN_EVIDENCE_INDEX.csv) |
| Inspect records, prompts and token groups | [Representation audit](representation_audit/README.md) |
| Compare the original and independent preprocessing samples | [Provenance](preprocessing_sensitivity/results/data_provenance.json) and [configuration ledger](preprocessing_sensitivity/results/collision_sensitivity.csv) |
| Inspect the experimental code | [Original notebook cells](code/README.md), [notebooks](notebooks/) and [follow-up package](followup_experiments/) |
| Review saved evaluations and statistical calculations | [Results](results/), [analysis scripts](statistical_analysis/) and [supplement](supporting_material/README.md) |
| Check the recorded software and hardware | [Environments](ENVIRONMENT.md), [RF protocols](docs/RANDOM_FOREST.md) and [training documentation](docs/TRAINING.md) |
| Understand the archival limits | [Provenance](provenance/README.md) and [weight verification](docs/WEIGHTS.md) |

The first reference sweep survives as a summary. The historical CICIoT2023 training subset lacks exact row fingerprints. The full source datasets, base models, tokenizer files and adapter binaries are external. The [reproduction guide](docs/RELEASE.md) distinguishes checks on saved arrays from fresh model runs.

## Citation and reuse

Cite the [software record](CITATION.cff) and the accompanying manuscript when using this work. The authors' software uses the [MIT license](LICENSE). The included samples retain their source terms. See [dataset credits and redistribution requirements](DATA_LICENSES.md) for citations, licenses and preprocessing details.
