# Historical experiments and RF replay

The `cell_*.py` files are retained notebook cells from the historical
experiments, not independent command-line programs. Their dependencies and
shared state are established by the corresponding notebooks in `../notebooks/`.
Original identifiers, comments, configuration values and output names are
preserved for traceability. Run notebook cells in their original order;
do not execute the individual cell files in arbitrary order.

The standalone CPU scripts are:

- `reproduce_rf.py`: replay the archived full-space and visible-window RF references.
- `rf_sampling_check.py`: repeat the five-seed sampling, splitting and RF fitting
  procedure using the fingerprint-verified full N-BaIoT corpus.

See [RF experiments](../docs/RANDOM_FOREST.md) for commands.
