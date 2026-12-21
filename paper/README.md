# Manuscript tables and figures

[Repository](../README.md) · [Claim-level evidence](../RESULTS_INDEX.md) · [Supplementary checks](details.md)

The exports below use the manuscript's numbering. The analysis reads local experiment records. Figures and tables can be regenerated independently from the repository root.

```sh
python paper/build_tables.py
python paper/render_figures.py
```

The table script writes into `reproduced/tables/` and compares the regenerated CSVs with [tables/](tables/). The plotting script writes into `reproduced/figures/`. These destinations keep locally generated files separate from the reference copies.

## Tables

| Table | CSV | How to read it |
| --- | --- | --- |
| 1 | [Transfer and random controls](tables/table_01_transfer.csv) | Each seed and random draw has a separate row. ASR is a proportion. Blank surrogate cells denote random controls. |
| 2 | [Input collisions](tables/table_02_collisions.csv) | Pair the two orders by dataset and tokenizer. The merge percentage uses 2,000 test rows. New overlap excludes complete numerical repeats. |
| 3 | [Visibility and RF accuracy](tables/table_03_visibility.csv) | Each tokenizer has minimum, median and maximum intact field counts across 64 probes. RF accuracy is a proportion. |
| 4 | [Budget comparison](tables/table_04_budgets.csv) | Accuracy deltas are signed proportions. Each proportional column uses its own largest loss. The RF visible loss is −0.1485 before rounding. Blank RF Jaccard denotes the reference set. |
| 5 | [Detection and evasion](tables/table_05_detection.csv) | The 42 training runs exclude two historical adapters. Metrics are means across runs. Sample standard deviations use percentage points. The `group` arm denotes representation-disjoint training. |
| 6 | [Cross-corpus agreement](tables/table_06_agreement.csv) | Flip counts include both directions of prediction change. Jaccard measures their overlap. |

The [split sensitivity supplement](../split_audit/README.md) reports the paired analysis accompanying Table 2. Table 2 retains the original single-split values.

## Table 7

The [measurement checklist](measurement_audit.md) interprets results from Sections 3.1–3.5. Its five rows are written in the manuscript. The six numerical exports above retain their original names and numbering.

## Figures

| Figure | Contents | Inputs |
| --- | --- | --- |
| [1](figures/figure_1.pdf) | Audit workflow | Schematic of the protocol in Section 2 |
| [2](figures/figure_2.pdf) | Sweep outcomes and budget comparisons | [Two historical sweeps](../results/paper_tables/two_sweeps_from_recorded_summary.csv) and [follow-up records](../results/followup/analysis/per_run_attack_metrics.csv) |
| [3](figures/figure_3.pdf) | Failure sets and signed margins | [Stored sets](../results/session2_defence/a26_flip_sets.npz) and [third-sweep margins](evidence/third_sweep_reference_margins.csv) |

The [seven supplementary CSVs](evidence/) provide supporting checks independently of the six numerical tables. The [evidence verifier](verify_evidence.py) compares them against predictions, group memberships, configuration records and archived summaries.
