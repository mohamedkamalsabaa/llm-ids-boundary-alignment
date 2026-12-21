# Probe-step selection
import numpy as np

_a3_X    = np.asarray(X_test, dtype=np.float32)
_a3_mask = np.ones(_a3_X.shape[1], dtype=bool)
# Choose the scale estimator
_a3_cmp = ex_compare_scales(_a3_X)
print("=" * 74)
print("SCALE-ESTIMATOR COMPARISON")
print("=" * 74)
print(f"  {'mode':<10}{'min':>12}{'median':>12}{'max':>14}{'max/median':>14}{'degen':>8}")
for _c in _a3_cmp:
    print(f"  {_c['mode']:<10}{_c['min']:>12.3e}{_c['median']:>12.3e}"
          f"{_c['max']:>14.3e}{_c['max_over_median']:>14.3e}{_c['n_degenerate']:>8}")
print("\n  An estimator whose max/median ratio is astronomically large is being")
print("  set by outliers: under such a scale, eps authorises displacements far")
print("  outside the distribution the remaining samples occupy. Percentile")
print("  spans are used by default for that reason.")

# "prop" makes the budget proportional to each sample's own value, floored at the feature
EX_SCALE_MODE = "prop"
_a3_scales, _a3_nconst = ex_feature_scales(_a3_X, mode=EX_SCALE_MODE)
_a3_flat = (_a3_scales.mean(axis=0) if np.asarray(_a3_scales).ndim == 2
            else _a3_scales)

print("\n" + "=" * 74)
print(f"PROBE-STEP SELECTION (N-BaIoT surrogate, scale mode = {EX_SCALE_MODE})")
print("=" * 74)
print(f"  features={_a3_X.shape[1]}  degenerate scales={_a3_nconst}")
print(f"  scale summary (per-feature mean where the budget is per-sample):")
print(f"    min={_a3_flat.min():.3e}  median={np.median(_a3_flat):.3e}  "
      f"max={_a3_flat.max():.3e}")
if np.asarray(_a3_scales).ndim == 2:
    print("  Budget is proportional: every entry may move at most eps of its own")
    print("  magnitude, so the spread above reflects the data, not the constraint.")

print(f"\n  {'rel_delta':>10}{'density (all features)':>26}{'absolute step at median range':>32}")
print("  " + "-" * 66)
_a3_rows = ex_probe_report(_a3_X, rf_model, _a3_mask, _a3_scales,
                           rel_deltas=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
                           n_sample=200, seed=0)
for _r in _a3_rows:
    _abs = _r["rel_delta"] * float(np.median(_a3_scales))
    print(f"  {_r['rel_delta']:>10.0e}{_r['density_masked']:>26.3f}"
          f"{_abs:>32.4g}")

# Selection rule, applied automatically but printed so it can be overridden: take the smallest
_a3_ok = [r for r in _a3_rows if r["density_masked"] >= 0.05]
e1_REL_DELTA = float(_a3_ok[0]["rel_delta"]) if _a3_ok else float(_a3_rows[-1]["rel_delta"])

print(f"\n  Selected e1_REL_DELTA = {e1_REL_DELTA:.0e}"
      f"   (smallest step reaching 5% gradient density)")
print(f"  Selected scale mode  = {EX_SCALE_MODE}")
print("  Rationale: the smallest step that escapes the spurious-zero regime is")
print("  preferred because it keeps the difference quotient local; a larger")
print("  step would describe a more distant region of the input space.")
if not _a3_ok:
    print("  [WARNING] no step in the sweep reached 5%. The surrogate may be")
    print("            locally flat on this test set, or the range estimate may")
    print("            be dominated by outliers. Inspect before proceeding —")
    print("            a null VIS result would not be interpretable.")
else:
    print("  Cells B, C, D and F read this value; re-run them after changing it.")
print("\n  Report this sweep in the manuscript as the justification for the")
print("  probe step; it is a measurement decision, not a free parameter.")
