# Random Forest experiments

## Fixed-split references

Use the archived split and the recorded CPU dependencies in
[ENVIRONMENT.md](../ENVIRONMENT.md).

```sh
python code/reproduce_rf.py
python results/rf_fixed_split_recalculation/recompute.py --split representation_audit/results/verified_split.npz --out reproduced/rf_fixed_split
```

These checks use the seed-42 split and do not estimate variability across
sampling seeds.

## Five-sampling-seed sweep

The original protocol is in `notebooks/defence_and_controls.ipynb`, cell 5
(zero-based). The full N-BaIoT CSV corpus is required. For each seed (42, 123,
7, 99, 2024), the same seed controls balanced sampling, both stratified
splits and RF fitting. The replay validates source hashes and the seed-42
split before reporting per-seed accuracy, sample standard deviation and a
clipped Student t interval.

```sh
python code/rf_sampling_check.py --data /path/to/nbaiot-dataset --output reproduced/rf_five_sampling_seeds.json
```

A fresh run produces a separate output file; it does not modify the archived
historical summary or fixed-split evidence.
