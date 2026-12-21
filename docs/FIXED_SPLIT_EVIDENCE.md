# Fixed-split RF recalculation

The separate CPU replay in `results/rf_fixed_split_recalculation/` uses
6,000 training rows and 2,000 test rows, 100 trees, seed 42 and one job.
Accuracy for the full 115, first seven and first ten features is 99.90%,
99.60% and 99.90%, respectively. The archived result uses scikit-learn 1.8.0.
It is not the five-sampling-seed experiment. The original accompanying note
is retained with the results.
