# Table 7 · Interpreting robustness measurements on N-BaIoT

[Manuscript outputs](README.md) · [Evidence index](../RESULTS_INDEX.md) · [Verification guide](../docs/RELEASE.md)

Table 7 is an interpretive checklist. It draws on the same records as the results section. Each entry below identifies the evidence behind one row. From the repository root, run `python verify.py --figures` in the documented CPU environment to verify the numerical inputs and regenerate Tables 1–6 and Figures 1–3.

| Question | Evidence behind the observation | Where to check |
|---|---|---|
| Do separate source records give separate model inputs? | The same input occurs 816 times in training (814 malicious, two benign), 285 times in validation and 300 times in the test set. | [Source records](../representation_audit/results/vulnerable_300_rows.csv) and [input membership checks](verify_evidence.py). The verifier compares token IDs and attention masks in the saved split. |
| How concentrated are the failures? | In the nonzero reference outcome, 300/998 eligible records evade (30.06%). One of 699 eligible clean input groups contains an evasion (0.143%). | In the [run metrics](../results/followup/analysis/per_run_attack_metrics.csv), select mode `training`, arm `original`, attack `historical_full_0.01` and seed 7. Compare `evaded / clean_detected` and `groups_any_evasion / eligible_groups`. |
| Does the lower ASR identify better detection? | Mean ASR and attacked recall are 0% and 69.75% for the disjoint configuration, against 9.018% and 90.80% for the reference configuration. | [Table 5](tables/table_05_detection.csv), rows `group` and `original`, columns `mean_asr_pct` and `attacked_recall_pct`. Each row averages ten training runs on the same test records. |
| What changed in zero-evasion tests? | Of 616 dependent evaluations, 460 show zero evasions. In 304, no eligible record changes its effective input. In the other 156, at least one does. | [Input changes](evidence/eligible_input_change_counts.csv), column `0`. Check the [run metrics](../results/followup/analysis/per_run_attack_metrics.csv) using `evaded == 0` and `changed_eligible == 0`. |
| Does one training run characterize the recipe? | Six, four and three runs out of ten show nonzero reference evasion in successive sweeps. The other runs show zero. Seeds and records recur across sweeps. | [First two sweeps](../results/paper_tables/two_sweeps_from_recorded_summary.csv) and [third sweep](evidence/third_sweep_reference_margins.csv). The first sweep survives as a summary. |

## Interpreting the 304 evaluations

Grouping the 304 rows with no changed eligible input by the recorded evaluation condition gives 264 evaluations with the disjoint-fit surrogates (six configurations across 44 adapters). The remaining 40 use the reference full-space surrogate with disjoint targets (four conditions across ten adapters). The fraction 304/460 depends on which conditions were included. It describes this experiment and should not be extrapolated to deployed systems.

## Scope of verification

The checks use stored predictions, token arrays, summaries and group assignments. They require no fresh model inference. Training inputs, raw weights and historical records have different availability. See the [weight evidence](../docs/WEIGHTS.md) and [recorded limitations](../provenance/README.md).
