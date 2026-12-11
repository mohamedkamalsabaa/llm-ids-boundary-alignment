# Historical VIS–HID comparison (descriptive)

The 36 paired configurations reuse target models and test records; the six dataset/model combinations each contribute six attack/budget configurations. The main manuscript retains mean differences (VIS minus HID) in accuracy change and conditional evasion. `visibility_paired_descriptive.csv` reconstructs these differences from `results/session1_main/e1_context_decomposition_nb.csv` and `e1_context_decomposition_cic.csv` using the original alignment key (dataset, model, attack, eps).

| Quantity | Mean difference | Historical paired d_z | Historical nominal Wilcoxon p |
|---|---:|---:|---:|
| Accuracy change | -0.0573333333 | -0.8330543 | 8.548820857e-7 |
| Conditional evasion | 0.1153881507 | 0.8123122 | 5.358051167e-7 |

The original code and complete E4 CSV remain unchanged (`code/cell_E_e4_stats.py`, `results/session1_main/e4_visibility_significance.csv`). The nominal p-values, standardized differences, and naive configuration-bootstrap intervals in that CSV do not establish independent-run inference. They are archived for transparency, not used to claim statistical significance. The paired context/precision comparisons are exploratory and do not establish equivalence.
