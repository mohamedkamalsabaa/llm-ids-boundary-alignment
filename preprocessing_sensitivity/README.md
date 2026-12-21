# Preprocessing sensitivity audit

See [data licenses and attributions](../DATA_LICENSES.md) for the included samples, changes, original sources and required dataset citations. Include that notice with redistributed samples.

This is the separate CPU-only three-corpus audit reported in Section 3.3 and Table 2 of the revised Computer Networks manuscript. It uses the original verified N-BaIoT split, and independent balanced seed-42 samples of CICIoT2023 and RT-IoT2022. The latter are independent samples, not reconstructions of the model-training splits. The CICIoT2023 preprocessing sample uses [CICIoT2023](https://www.kaggle.com/datasets/himadri07/ciciot2023) whereas the author confirms that CICIoT2023 model experiments used [CICIoT2023-1M](https://www.kaggle.com/datasets/ioannispan/ciciot2023-1m). Exact version and sampled-row fingerprints for the model experiments are not retained. No new model training or inference is part of this audit.

- `audit_three_corpora.ipynb`: executed Kaggle notebook, including its actual output and baseline token-ID/mask checks. For a fresh run, attach the input archive contents under `inputs/collision_inputs`, the two matching tokenizer model inputs, and the source datasets identified in `results/data_provenance.json`; adjust paths to the environment. The notebook checks the original N-BaIoT split and tokenizer hashes before running the grid.
- `inputs/collision_inputs/`: the archived N-BaIoT audit inputs and fingerprints.
- `results/`: 14-configuration ledger, group memberships, overlap and mixed-label tables, sample provenance, environment, baseline checks and original result manifest. The two `*_new_split.npz` files are sampled third-party data, not original source corpora. These samples and the N-BaIoT inputs remain subject to their source terms. No additional redistribution license is granted here. Source references, hashes and sampling details are provided in the provenance records and notebook. The saved-array checks require the listed files.
- `verify_sensitivity.py`: independently recomputes 22 metrics per ledger row from saved group memberships (228 rows; 5,016 comparisons) and validates the original 14 file hashes. It does not rerun tokenizer encoding or verify raw source CSVs.

Run from repository root:

```bash
pip install -r requirements-verify.txt
python preprocessing_sensitivity/verify_sensitivity.py
```

The alternative order is a fixed label-independent permutation of the same 40 fields (16–30, 1–15, 31–40). New merge groups contain distinct stored float32 vectors among test rows. New train overlap counts test rows whose representation, but not full numeric vector, occurs in training. The deterministic-classifier error bound is the sum of the minority-label counts in each test group; it is not measured model performance. Neither the alternative order's prevalence nor cross-corpus adversarial evasion is established.
