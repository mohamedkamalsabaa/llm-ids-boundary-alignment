# Evidence by manuscript section

The manuscript has three figures, six numerical tables and one interpretive checklist (Table 7). The [tables and figures guide](paper/README.md) maps the additional descriptive checks to archived evidence. Historical source records are preserved, with original limitations in [HISTORICAL_RESULTS_INDEX.md](provenance/HISTORICAL_RESULTS_INDEX.md). The numbering in that historical index refers to the old manuscript. Below, `F` = `followup_experiments/`, `R` = `results/followup/`, `A` = `results/followup/analysis/`. The archived predictions are in `R/IDS_Analysis_Only.tar.gz` (original paths inside archive). For the follow-up metrics, `statistical_analysis/recompute_audit.py` recomputes them from stored arrays without GPU.

| Manuscript location | Implementation | Evidence / scope |
|---|---|---|
| Sections 2.1–2.4, Fig. 1: original pipeline, visibility, budgets, provenance | `code/`, `notebooks/`, `representation_audit/` | Historical index; original data, tokenizer fingerprints and historical results retained |
| Supplement only — historical five-seed RF sweep | `notebooks/defence_and_controls.ipynb` cell 5, `code/rf_sampling_check.py` | Historical summary in the companion README (individual records unavailable); full-corpus replay uses original sampling/split/RF seeds and fingerprint gates; fixed-split recalculation is separate |
| Section 2.5: 42 new runs, splits, paired seeds, AMP policy, fixed reference attacks | `F/common.py`, `F/prepare.py`, `F/extend_plan.py`, `F/extension_utils.py`, `F/run.py`, `F/stage.py` | `F/prepared/plan.json`, `extension.json`, corresponding NPZs; `R/runtime_4090.json`, `R/coverage.json`, raw config, log and audit records |
| Section 3.1, Fig. 2a: sweep counts 4/6, 6/4 and 7/3 | `verify_paper.py`, `F/run.py`, CPU analysis | `results/paper_tables/two_sweeps_from_recorded_summary.csv`, `A/per_run_attack_metrics.csv`; first historical sweep summary only |
| Section 3.1: fixed-seed backend requests | `code/cell_A18_determinism.py` | `warn_only=True` requests deterministic algorithms without guaranteeing every operation; original runs unchanged |
| Section 3.2: 300 distinct rows, two full float32 vectors, one effective input; 816/285/300 reuse | `representation_audit/analyze_samples.py`, `summarize_representation.py`, `F/common.py` | `representation_audit/results/`, historical index; `F/prepared/plan.npz`, `extension.npz` |
| Section 3.2: direct 300/998 vs 1/699; 616 evaluations, 460 zero and 156 exactly 300, none outside cluster | `F/run.py`, `statistical_analysis/recompute_audit.py` | `A/per_run_attack_metrics.csv` and raw predictions; dependent evaluations |
| Section 3.2, Fig. 3a and Table 1: 8 guided, 6 random, Jaccard 1, union 295 | `code/cell_A25_window_matched_attack.py`, `cell_A26_window_random_and_sets.py`, `verify_paper.py` | `results/session2_defence/a26_flip_sets.npz` and historical index; original heatmap numerical evidence |
| Section 3.2: full-space random controls | `code/cell_A21_attack_validity.py` | `results/session2_defence/a21_attack_validity.csv`; reference-zero adapter: 1.40–1.60% targeted evasion for the three dense controls |
| Sections 2.3 and 3.3, repeated stratified partitions | [Split verifier](split_audit/verify_splits.py) and [offline notebook](split_audit/Multi_Split_Audit_CPU_v3_Standalone.ipynb) | [Protocol and measurements](split_audit/README.md) for 100 paired splits per fixed cohort. No model outcomes are recomputed. |
| Section 3.4, Tables 3–4: historical visibility and budgets | `code/cell_B_e1_nbaiot.py`, `cell_A2_scale_aware.py`, historical notebooks, `verify_paper.py` | Historical index (old Tables I–II); PGD corrected records in `results/session3_pgd_corrected/` |
| Section 3.4: VIS–HID paired contrasts | `code/cell_E_e4_stats.py` | `supporting_material/VIS_HID_STATISTICAL_NOTE.md`, `visibility_paired_descriptive.csv`; dependent configurations |
| Section 3.4, Fig. 2b: full and window RF counts over four budgets | `F/extend_plan.py`, `F/run.py`, CPU analysis | `A/summary_by_arm_attack.csv`; exact attack names `historical_full_0.01` etc.; reference windows remain fixed |
| Section 3.5, Table 5: disjoint/matched performance and cluster detection | `F/common.py`, `F/run.py`, CPU analysis | `A/per_run_attack_metrics.csv`, `A/paired_seed_comparisons.csv`, [complete Table 5](paper/tables/table_05_detection.csv); equal test set; size/class matched only |
| Section 3.6: context 512, FP16 LoRA, paired comparisons and binomial intervals | `F/extend_plan.py`, `F/run.py`, CPU analysis | `A/summary_by_arm_attack.csv`, `A/paired_seed_comparisons.csv`; no pure precision-only causal attribution |
| Section 3.7, Table 6: cross-corpus agreement | `code/cell_A7_agreement.py`, `cell_A7c_agreement_cic.py`, `cell_A27_boundary_alignment.py`, `verify_paper.py` | historical index (old Table IV); weak CIC surrogate, no generalization claim |
| Section 3.7: original 11 pre-specified analyses / 34 weight statistics | `code/cell_A15_margin_test.py`, `cell_A17_weight_battery.py`, `verify_paper.py` | `supporting_material/historical_prespecified_analyses.tex`, archived A15/A17 records |
| Sections 3.2 and 3.7, Fig. 3b: third-sweep signed margins and exploratory 73-statistic screen, family-wise p=0.65 | `statistical_analysis/recompute_audit.py`, `weight_screen.py` | `A/exploratory_margin_screen.csv`, `A/weight_screen_73.csv`, `R/weight_statistics.json`; weight features extracted, not newly inferred |
| Section 3.8, detection on the same traffic | [Table 5](paper/tables/table_05_detection.csv), rows `original` and `group` | The difference in mean attacked recall is 90.80% minus 69.75% = 21.05 percentage points across ten runs per configuration. Compare `attacked_recall_pct` with `mean_asr_pct` on the same test records. |
| Section 4, Table 7 | [Measurement audit](paper/measurement_audit.md) | Synthesis of Sections 3.1–3.5 and Table 5. Reuses verified measurements. |
| Discussion and conclusion | All above | Limit claims to this representation, split and attack construction. No claim of packet realizability, strong group-fitted robustness or universal generalization. |

The README and runtime record identify missing adapter binaries and the distinction between replay manifests and the original execution manifest. Full raw model weights are intentionally omitted. Optional figure generation is provided by the companion plotting script.

## Supplementary checks

All companion CSV files are in [paper/evidence](paper/evidence/). The script `paper/verify_evidence.py` verifies the following against the saved records.

| Location | Evidence |
| --- | --- |
| §3.1 and Figs. 2a, 3b | `archived_environment_records.csv`, `results/session1_main/a18_determinism.csv`, `results/session2_defence/a22_robust_determinism.csv`, and `third_sweep_reference_margins.csv`: seed 42 changes from 300 to zero evasions; seed 88 changes from zero to 300. A session log alone cannot identify the cause of a changed seed outcome. |
| §3.2 and Discussion | `eligible_input_change_counts.csv` and the saved input IDs, masks and predictions. On the third-sweep reference condition, 301 records change, of which exactly 300 are eligible. 304/460 zero-evasion evaluations (66.09%) change no eligible effective input; dependent evaluations. |
| §3.2: source-precision stages | `representation_audit/results/vulnerable_before_float32.npz`, `followup_experiments/inputs/verified_split.npz`: 300 full float64 vectors, two float32 vectors (162/138 test; 434/380 malicious train), one float64 first-40 prefix; verified by companion script. |
| §3.2, Fig. 3b and §3.7 | `third_sweep_reference_margins.csv`, signed margins of the ten original third-sweep models. |
| §3.2–3.3 | Source subtype labels, Qwen and Llama group assignments, N-BaIoT block equality and RT-IoT2022 prefix partitions checked by the supplementary verifier. |
| §3.4 and Fig. 2b | On the same ten reference models, full RF gives 3/2/3/8 and window RF gives 4/8/10/10 runs with evasion in ascending budget order. `rf_wilson_intervals.csv` and `e4_visibility_significance.csv` preserve the record-level and dependent comparison results. |
| §3.4, Table 4 | `results/session1_main/a4_budget_calibration.csv` is RF-only. The per-budget Llama values in `e1_context_decomposition_nb.csv` and the absolute-budget flip overlap use separate records. |
| §3.5, Table 5 | `archived_disjoint_rf_calibration.csv` covers the RF controls. Table 5 covers Llama models. The RF calibration totals alone cannot determine within-group RF recall. Exact shared-input membership from `F/prepared/plan.npz` is 816/572/0 in original/size-matched/disjoint training, checked in the companion script. |
| §3.7, Table 6 | `nbaiot_flip_agreement.csv` distinguishes RF, LLM and shared prediction changes. |

## Direct trace for the principal claims and recommendations

All paths below are relative to the repository root. `RUN_EVIDENCE_INDEX.csv`
lists one row per evaluated adapter; its four file columns refer to members of
`results/followup/IDS_Analysis_Only.tar.gz`, not loose files. The unique
join key for the 616 evaluations in `results/followup/analysis/per_run_attack_metrics.csv`
is `(mode, arm, seed, attack)`. The three sweep labels in Fig. 2a
must not be counted as independent trials.

| Claim or recommendation | Exact evidence and selection | Configuration / verification |
|---|---|---|
| R1: audit effective-input overlap (Sections 3.2, 3.5; Table 5) | `representation_audit/results/shared_prompt_across_splits.csv`, `representation_metrics.json`, `test_rows_audited.csv`; `results/followup/analysis/per_run_attack_metrics.csv`, training rows, `arm=group,matched,original`, `attack=historical_full_0.01`; columns `cluster_detected`, `clean_acc`, `clean_group_macro_accuracy`, `outside_recall` | `followup_experiments/prepared/plan.json` and `plan.npz` (original/group/matched splits), `common.py`, `prepare.py`; `verify_paper.py`, `statistical_analysis/recompute_audit.py` |
| R2: report row and distinct-input metrics (Section 3.2) | `representation_audit/results/vulnerable_300_rows.csv`, `vulnerable_before_float32.npz`, `source_precision_checks.json`, `LLaMA-3.2-1B_test_tokens.npz`; direct neural evidence: historical `mode=historical,arm=original,seed=7,attack=historical_full_0.01`, columns `evaded`, `clean_detected`, `groups_any_evasion`, `eligible_groups`, `row_asr`, `group_any_asr` | `representation_audit/analyze_samples.py`, `summarize_representation.py`; `RUN_EVIDENCE_INDEX.csv` links actual stored neural predictions and config; `recompute_audit.py` |
| R3: verify surrogate effectiveness and changed-input coverage (Sections 3.4–3.5; Tables 3–4, Fig. 2b) | `results/session1_main/e1_visibility_nb.json`, `e1_context_decomposition_nb.csv`, `a5_visible_surrogate.csv`, `a4_budget_calibration.csv`; `results/paper_tables/table_ii_fgsm_by_epsilon.csv`; `followup_experiments/prepared/plan.json`, `extension.json` (RF guard); `per_run_attack_metrics.csv`, `attack=group_full_0.01,group_window_0.01` and other recorded budgets, columns `changed_eligible`, `evaded`, `clean_detected` | Original notebook and `code/cell_A5_visible_surrogate.py`, `cell_A2_scale_aware.py`; `followup_experiments/extend_plan.py`, `run.py`; `verify_paper.py`, `recompute_audit.py`. Weak attacks do not establish robustness. |
| R4: joint clean and attacked malicious recall alongside conditional ASR (Section 3.5; Table 5) | `per_run_attack_metrics.csv`, training `arm=group`, `attack=historical_full_0.01`, columns `clean_malicious_recall`, `attacked_miss_rate`, `cluster_detected`, `cluster_evaded`, `row_asr`; attacked recall = 1 minus attacked miss rate | Same fixed test set, 10 group runs; `RUN_EVIDENCE_INDEX.csv`, `recompute_audit.py`. Zero cluster eligibility is not successful defense. |
| R5: multiple training runs (Section 3.1; Fig. 2a) | `results/paper_tables/two_sweeps_from_recorded_summary.csv`, `results/session1_main/a13_seed_distribution.csv`, `results/session1_main/a18_result.json`; new sweep `per_run_attack_metrics.csv`, `mode=training,arm=original,attack=historical_full_0.01`, columns `seed`, `row_asr`, `clean_acc` | `code/cell_A13_seed_distribution.py`, `cell_A18_determinism.py`, `followup_experiments/run.py`; historical first sweep is a recorded summary, not fresh inference. |
| Collision versus unresolved adapter response (Sections 3.2, 3.7, 4) | `results/session2_defence/a26_flip_sets.npz`, `a26_window_random_and_sets.csv`; `representation_audit/results/representation_metrics.json`; `results/session1_main/a15_result.json`, `a17_result.json`; `results/followup/analysis/exploratory_margin_screen.csv`, `weight_screen_73.csv`, `results/followup/weight_statistics.json` | `code/cell_A15_margin_test.py`, `cell_A17_weight_battery.py`; `statistical_analysis/weight_screen.py`. Collision explains failure multiplicity under the tested attack, not the adapter-specific decision mechanism. |
| 616 evaluated configurations; 460 zero, 156 with 300 evasions | All rows of `per_run_attack_metrics.csv`; count `evaded`, check `outside_evaded=0`. Filter by `mode=training` to exclude the two historical adapters when reproducing Table 5. | `RUN_EVIDENCE_INDEX.csv`; 44 adapters × 14 distinct attack names; archived outputs, not independent samples. |

For a concrete lookup, filter the metrics CSV by `historical,original,7,historical_full_0.01`.
The matching manifest row identifies the stored `config.json`, `metrics.json`,
`predictions.npz` and `DONE.json` inside the archive. The same selection yields
300/998 row-level and 1/699 group-level evasion; `recompute_audit.py` reads the
stored predictions, token arrays, split labels and attack arrays to reproduce
the metrics. To verify the archived evidence from repository root, run
`python -m pip install -r requirements-verify.txt` followed by `python verify.py`.
No GPU is required for that verification. Fresh training and inference are
separate procedures requiring the appropriate datasets and model files.

The CICIoT2023 model-experiment distribution is author-confirmed: [CICIoT2023-1M](https://www.kaggle.com/datasets/ioannispan/ciciot2023-1m). Exact dataset version and sampled-row fingerprints are not retained. The separate preprocessing audit uses [CICIoT2023](https://www.kaggle.com/datasets/himadri07/ciciot2023). Some run-level files are unavailable; the linked evidence index identifies the coverage of these records. The five-seed RF protocol is
replayable with the original full source data; its historical aggregate is not
established by the fixed-split RF check. Raw adapter weights are not distributed.

## Separate preprocessing sensitivity audit (Section 3.3, Table 2)

See `preprocessing_sensitivity/README.md` for the executed notebook, exact configuration and provenance, saved group assignments, and CPU verification. Table 2 uses `collision_sensitivity.csv` rows with `stage=tokenized`, `scope=all_test`, and `configuration=reference` or `alternate_order`; the columns are `unique_inputs`, `rows_in_new_merge_groups / test_rows`, and `new_train_overlap_rows`. The exclusion results use `scope=excluding_known_300_test_rows`; the mixed-label error bounds use `unavoidable_test_errors`. New samples are not the earlier training splits. The audit does not establish adversarial robustness on these samples.
