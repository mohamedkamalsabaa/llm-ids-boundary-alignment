# Split sensitivity of the representation audit

This supplement supports Sections 2.3 and 3.3. Table 2 retains the original split. The paired analysis below excludes that split. Each of the 100 repartitions per corpus reuses its fixed sample of 10,000 records. It measures sensitivity to partition choice. It provides no fresh model inference, ASR estimates, or evidence for generalization to unseen networks.

## Check the results

From the repository root, with the usual CPU verification dependencies installed, run

```sh
python verify.py --integrity-only
python split_audit/verify_splits.py
```

The second command uses the original group arrays in [preprocessing_sensitivity](../preprocessing_sensitivity/README.md). It verifies input and output hashes, reconstructs all 300 split fingerprints, checks the two feature orders in 1,200 rows and repeats the 100 N-BaIoT exclusion checks. It is separate from the historical verification pipeline.

To recompute the entire 8,400-row ledger, run the single code cell in [the offline notebook](Multi_Split_Audit_CPU_v3_Standalone.ipynb). It embeds the saved group assignments, the baseline ledger and the original cluster indices, preserving their contents. It first matches 5,016 baseline values, then writes `Split_audit_results.zip` to the working directory. The reference CSVs under [results](results/) are the supplied Kaggle outputs. Their seven SHA-256 hashes match the [local protocol](protocol_local.json). Only the Python, NumPy and pandas version fields differ between the [Kaggle protocol](results/protocol.json) and local protocol. These runs use the same data and seeds.

## Paired change in the percentage of test rows in new merge groups

A new merge group has at least two distinct full float32 vectors among the test records sharing the same effective input. The unit is a test record. Each pair compares the alternative feature order with the reference order using exactly the same 2,000 test rows. Positive values indicate an increase under reordering. The SD is the sample standard deviation of the 100 paired changes in percentage points. Repeated use of the same records limits inference to the fixed sample.

| Corpus | Tokenizer | Mean change (pp) | SD (pp) | Higher | Lower | Tied |
|---|---|---:|---:|---:|---:|---:|
| N-BaIoT | Llama | −0.1485 | 0.1154 | 0 | 77 | 23 |
| N-BaIoT | Qwen | −2.6550 | 0.3430 | 0 | 100 | 0 |
| CICIoT2023 | Llama | +24.3480 | 0.7507 | 100 | 0 | 0 |
| CICIoT2023 | Qwen | +39.4375 | 0.6114 | 100 | 0 | 0 |
| RT-IoT2022 | Llama | +97.4175 | 0.3103 | 100 | 0 | 0 |
| RT-IoT2022 | Qwen | +97.4255 | 0.3092 | 100 | 0 | 0 |

## Reading the archived files

- [Split metrics](results/split_metrics.csv) and [summaries](results/summary.csv) cover 100 stratified 60/20/20 partitions per corpus, 14 configurations and two tokenizers. Each class contributes 3,000 training, 1,000 validation and 1,000 test rows.
- [Paired differences](results/paired_differences.csv) and [paired summaries](results/paired_summary.csv) report alternative minus reference. Filter the summary to `metric=merge_pct` for the comparison above.
- [Fingerprints](results/split_fingerprints.csv) cover ordered train, validation and test row indices concatenated as little-endian int64. NumPy PCG64 uses a separate seed sequence for each seed (1000–1099) and corpus ID.
- [Reference group](results/nbaiot_reference_group.csv) tracks the whole 1,401-row reference Llama group, including 1,399 malicious and two benign records. Between 247 and 326 malicious members entered the test partition (mean 279.85). These are group membership counts.
- [Exclusion analysis](results/nbaiot_outside_reference_group.csv) drops all test members of that Llama group in each split, keeping training and validation intact. Additional merges affected 0.71% of remaining records on average across splits. At least one additional merge occurred in all 100 splits.

See [data sources and licenses](../DATA_LICENSES.md) for credits, scope of the original samples and transformations.
