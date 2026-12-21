# Supplementary evidence

## Input changes and evasion

In the [input-change table](evidence/eligible_input_change_counts.csv), each observation describes one adapter and one evaluation condition. An eligible record is a malicious record detected before perturbation. The first column indicates whether at least one eligible token sequence or attention mask changed.

| Eligible input changed | Zero evasions | 300 evasions |
| --- | ---: | ---: |
| No | 304 | 0 |
| Yes | 156 | 156 |

The ratio 304/460 (66.09%) is descriptive. These evaluations share data and models.

## Source precision and split membership

The [saved float64 vectors](../representation_audit/results/vulnerable_before_float32.npz) are all distinct. Casting all 115 fields to float32 leaves two vectors with 162 and 138 test records and 434 and 380 matching malicious training records. Selecting the first 40 fields already yields one vector at float64 precision.

| Split condition | Shared input in training | Shared input in validation |
| --- | ---: | ---: |
| Reference | 816 (814 malicious) | 285 (all malicious) |
| Size matched | 572 (570 malicious) | 285 (all malicious) |
| Representation disjoint | 0 | 0 |

The [verifier](verify_evidence.py) uses stored token IDs and attention masks. It reads the archived split plan without re-encoding the prompts.

## Training sessions

The [seed-42 repeats](../results/session1_main/a18_determinism.csv) yielded 300 evasions on each of ten runs. The [seed-88 repeats](../results/session2_defence/a22_robust_determinism.csv) yielded zero on each of five runs. The [third sweep](evidence/third_sweep_reference_margins.csv) recorded zero for seed 42 and 300 for seed 88. The cause of the change remains unresolved.

## Historical RF sampling summary

The reported aggregate across sampling seeds 42, 123, 7, 99 and 2024 was **0.9994 ± 0.0005** clean accuracy (sample SD), with a reported 95% t interval of [0.9987, 1.0000]. The individual historical outputs are unavailable. The [RF protocol](../docs/RANDOM_FOREST.md) changes sampling, splitting and fitting seeds together. The fixed-split result cannot verify that aggregate.
