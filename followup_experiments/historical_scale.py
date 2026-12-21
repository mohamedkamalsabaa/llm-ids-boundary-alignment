# Scale-aware probing and perturbation budget [INSERT AFTER CELL A]
import numpy as np

EX_REL_DELTA = 1e-3  # Probe step as a fraction of each feature's scale
# Number of rows sampled when measuring the effective context.
EX_PROBE_N = 64
EX_SCALE_MODE = "prop"  # Per-sample proportional; see ex_feature_scales


def ex_scale_matrix(scales, n_rows, n_cols):
    """Normalize a scale specification to an (n_rows, n_cols) array."""
    s = np.asarray(scales, dtype=np.float32)
    if s.ndim == 1:
        assert s.shape[0] == n_cols, f"scale vector length {s.shape[0]} != {n_cols}"
        return np.broadcast_to(s, (n_rows, n_cols))
    assert s.shape == (n_rows, n_cols), f"scale matrix {s.shape} != {(n_rows, n_cols)}"
    return s


def ex_feature_scales(X, mode="p1p99", floor=1e-12):
    """Per-feature scale used for both the probe step and the budget."""
    X = np.asarray(X, dtype=np.float64)
    if mode == "minmax":
        s = X.max(axis=0) - X.min(axis=0)
    elif mode == "p1p99":
        s = np.percentile(X, 99, axis=0) - np.percentile(X, 1, axis=0)
    elif mode == "iqr":
        s = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
    elif mode == "std":
        s = X.std(axis=0)
    elif mode == "prop":
        med = np.median(np.abs(X), axis=0)
        med = np.where(med <= 0, np.maximum(np.abs(X).mean(axis=0), floor), med)
        s = np.maximum(np.abs(X), med)  # (n_samples, n_features)
        return np.maximum(s, floor).astype(np.float32), 0
    else:
        raise ValueError(f"unknown scale mode: {mode!r}")
    n_degenerate = int((s <= 0).sum())
    # A degenerate scale means the feature is constant over the central mass of the data.
    if n_degenerate:
        full = X.max(axis=0) - X.min(axis=0)
        s = np.where(s <= 0, full, s)
    s = np.maximum(s, floor)
    return s.astype(np.float32), n_degenerate


def ex_compare_scales(X):
    """Summary of every scale estimator, for choosing one on evidence."""
    out = []
    for m in ("minmax", "p1p99", "iqr", "std", "prop"):
        s, nd = ex_feature_scales(X, mode=m)
        s64 = np.asarray(s, dtype=np.float64)
        if s64.ndim == 2:
            # Summarize the per-sample budget by what it permits relative to each entry's own magnitude
            s64 = s64.mean(axis=0)
        out.append({"mode": m, "min": float(s64.min()),
                    "median": float(np.median(s64)), "max": float(s64.max()),
                    "max_over_median": float(s64.max() / max(np.median(s64), 1e-12)),
                    "n_degenerate": nd})
    return out


def ex_rf_grad_sign_scaled(X_cur, model, mask, scales, rel_delta=EX_REL_DELTA):
    """`ex_rf_grad_sign` with a per-feature probe step of rel_delta * range_j."""
    S = ex_scale_matrix(scales, X_cur.shape[0], X_cur.shape[1])
    g = np.zeros_like(X_cur, dtype=np.float32)
    for j in np.flatnonzero(mask):
        d = rel_delta * S[:, j]  # Per-sample probe step
        if not np.any(d > 0):
            continue  # Degenerate coordinate
        Xp = X_cur.copy(); Xp[:, j] += d
        Xm = X_cur.copy(); Xm[:, j] -= d
        denom = np.where(d > 0, 2 * d, 1.0)
        g[:, j] = -np.sign((model.predict_proba(Xp)[:, 1] -
                            model.predict_proba(Xm)[:, 1]) / denom)
    return g


def ex_fgsm_scaled(X_orig, grad_sign, eps, mask, X_min, X_max, scales):
    """FGSM with a per-feature budget eps_j = eps * range_j."""
    S = ex_scale_matrix(scales, X_orig.shape[0], X_orig.shape[1])
    step = np.zeros_like(X_orig, dtype=np.float32)
    step[:, mask] = (eps * S[:, mask]) * grad_sign[:, mask]
    return np.clip(X_orig + step, X_min, X_max).astype(np.float32)


def ex_pgd_scaled(X_orig, eps, K, model, mask, X_min, X_max, scales,
                  alpha_frac=2.5, seed=None, rel_delta=EX_REL_DELTA,
                  verbose_every=0):
    """PGD with per-feature budget and step size, gradient re-estimated at the current iterate"""
    S       = ex_scale_matrix(scales, X_orig.shape[0], X_orig.shape[1])
    eps_mat = (eps * S).astype(np.float32)
    alpha   = (alpha_frac * eps_mat / K).astype(np.float32)
    X_adv   = X_orig.copy().astype(np.float32)
    # The budget is anchored to the ORIGINAL point, so the ball does not drift as the iterate
    lo, hi  = X_orig - eps_mat, X_orig + eps_mat

    if seed is not None:
        rng   = np.random.RandomState(seed)
        start = (rng.uniform(-1, 1, size=X_orig.shape) * eps_mat).astype(np.float32)
        start[:, ~mask] = 0.0
        X_adv = np.clip(np.clip(X_adv + start, lo, hi), X_min, X_max)

    for step in range(K):
        g   = ex_rf_grad_sign_scaled(X_adv, model, mask, S, rel_delta)
        upd = np.zeros_like(X_adv, dtype=np.float32)
        upd[:, mask] = alpha[:, mask] * g[:, mask]
        X_adv = np.clip(np.clip(X_adv + upd, lo, hi), X_min, X_max)
        if verbose_every and (step + 1) % verbose_every == 0:
            print(f"      PGD step {step + 1}/{K}")
    return X_adv


def ex_probe_report(X, model, mask, scales, rel_deltas=(1e-4, 1e-3, 1e-2, 1e-1),
                    n_sample=200, seed=0):
    """Gradient density as a function of the relative probe step."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=min(n_sample, len(X)), replace=False)
    Xs  = np.asarray(X, dtype=np.float32)[idx]
    _S  = np.asarray(scales, dtype=np.float32)
    Ss  = _S[idx] if _S.ndim == 2 else _S
    out = []
    for rd in rel_deltas:
        g = ex_rf_grad_sign_scaled(Xs, model, mask, Ss, rd)
        out.append({"rel_delta": rd,
                    "density_masked": float((g[:, mask] != 0).mean()),
                    "density_all":    float((g != 0).mean())})
    return out


_ex_scales_demo, _ex_n_const = (None, 0)
if "X_test" in globals():
    _ex_scales_demo, _ex_n_const = ex_feature_scales(X_test, mode=EX_SCALE_MODE)

print("=" * 70)
print("CELL A2 — scale-aware probing loaded")
print("=" * 70)
print("  exported: ex_feature_scales, ex_compare_scales,")
print("            ex_rf_grad_sign_scaled, ex_fgsm_scaled, ex_pgd_scaled,")
print("            ex_probe_report")
print(f"  default probe step: {EX_REL_DELTA} x scale   scale mode: {EX_SCALE_MODE}")
if _ex_scales_demo is not None:
    _ex_scales_demo = np.asarray(_ex_scales_demo)
    if _ex_scales_demo.ndim == 2:
        _ex_scales_demo = _ex_scales_demo.mean(axis=0)
    print(f"\n  N-BaIoT feature scales: min={_ex_scales_demo.min():.3e}  "
          f"median={np.median(_ex_scales_demo):.3e}  max={_ex_scales_demo.max():.3e}")
    print(f"  ratio max/min = {_ex_scales_demo.max()/max(_ex_scales_demo.min(),1e-12):.3e}"
          f"   degenerate (fell back to full range): {_ex_n_const}")
    print("  A single absolute step cannot be appropriate across that span,")
    print("  which is why the absolute-delta run reported near-zero gradients.")
