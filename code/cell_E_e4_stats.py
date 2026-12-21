# E4: Statistical analysis of E1 visibility comparisons
import numpy as np, pandas as pd, os, json
from scipy import stats as e4_stats

print("=" * 78)
print("E4 — STATISTICAL ANALYSIS")
print("=" * 78)

e4_WORKDIR = "/kaggle/working"
e4_out = []


def e4_paired_test(a, b, label, n_boot=10000, seed=0):
    """Paired comparison of two aligned vectors."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"{label}: unaligned inputs {a.shape} vs {b.shape}"
    d = a - b
    n = len(d)
    rec = {"comparison": label, "n_pairs": int(n),
           "mean_a": float(a.mean()) if n else np.nan,
           "mean_b": float(b.mean()) if n else np.nan,
           "mean_diff": float(d.mean()) if n else np.nan}

    if n < 3:
        rec.update({"note": "fewer than 3 pairs — no test performed",
                    "statistic": np.nan, "p_value": np.nan, "cohens_d": np.nan,
                    "ci_low": np.nan, "ci_high": np.nan})
        return rec
    if np.allclose(d, 0):
        rec.update({"note": "all differences exactly zero",
                    "statistic": 0.0, "p_value": 1.0, "cohens_d": 0.0,
                    "ci_low": 0.0, "ci_high": 0.0})
        return rec

    try:
        _st, _p = e4_stats.wilcoxon(a, b, zero_method="wilcox",
                                    alternative="two-sided")
    except ValueError as _err:  # e.g. every pair identical
        _st, _p = np.nan, np.nan
        rec["note"] = f"wilcoxon unavailable: {_err}"

    _sd = d.std(ddof=1)
    _dz = float(d.mean() / _sd) if _sd > 0 else np.inf
    _rng = np.random.RandomState(seed)
    _boot = np.array([d[_rng.randint(0, n, n)].mean() for _ in range(n_boot)])
    _lo, _hi = np.percentile(_boot, [2.5, 97.5])

    rec.update({"statistic": float(_st) if _st == _st else np.nan,
                "p_value": float(_p) if _p == _p else np.nan,
                "cohens_d": _dz, "ci_low": float(_lo), "ci_high": float(_hi),
                "note": rec.get("note", "")})
    return rec


def e4_load(path, tag):
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"  loaded {tag}: {len(df)} rows")
        return df
    print(f"  [skip] {tag} not found at {path}")
    return None


print("\nInputs")
print("-" * 78)
e4_e1 = pd.concat(
    [d for d in (e4_load(f"{e4_WORKDIR}/e1_context_decomposition_nb.csv", "E1 N-BaIoT"),
                 e4_load(f"{e4_WORKDIR}/e1_context_decomposition_cic.csv", "E1 CICIoT2023"))
     if d is not None], ignore_index=True) if any(
    os.path.exists(f"{e4_WORKDIR}/e1_context_decomposition_{s}.csv")
    for s in ("nb", "cic")) else None


# E4.1 E1: is the visible-only attack weaker than the full attack?
if e4_e1 is not None:
    print("\n" + "-" * 78)
    print("E4.1  Effective-context decomposition (E1)")
    print("-" * 78)
    _t = e4_e1[(e4_e1.role == "target") & (e4_e1.variant.isin(["ALL", "VIS", "HID"]))]
    _key = ["dataset", "model", "attack", "eps"]

    def _aligned(frame, var_a, var_b, column="delta"):
        """Return two vectors indexed identically by configuration."""
        _ga = (frame[frame.variant == var_a]
               .groupby(_key, dropna=False)[column].mean().sort_index())
        _gb = (frame[frame.variant == var_b]
               .groupby(_key, dropna=False)[column].mean().sort_index())
        _idx = _ga.index.intersection(_gb.index)
        return _ga.loc[_idx].values, _gb.loc[_idx].values, _idx

    for _pair in (("ALL", "VIS"), ("ALL", "HID"), ("VIS", "HID")):
        _va, _vb, _idx = _aligned(_t, _pair[0], _pair[1])
        if len(_idx) == 0:
            continue
        e4_out.append(e4_paired_test(
            _va, _vb, f"E1 delta: {_pair[0]} vs {_pair[1]} (all targets)"))

    # The same comparison on evasion ASR, which is what the verdict keys on
    if "evasion_asr" in _t.columns:
        for _pair in (("VIS", "HID"), ("ALL", "VIS")):
            _va, _vb, _idx = _aligned(_t, _pair[0], _pair[1], "evasion_asr")
            if len(_idx) >= 3:
                e4_out.append(e4_paired_test(
                    _va, _vb,
                    f"E1 evasion ASR: {_pair[0]} vs {_pair[1]} (all targets)"))

    # Per-model, since the decision rule is applied model by model
    for _mdl in sorted(_t.model.unique()):
        _m = _t[_t.model == _mdl]
        _va, _vb, _idx = _aligned(_m, "VIS", "HID")
        if len(_idx) >= 3:
            e4_out.append(e4_paired_test(_va, _vb,
                                         f"E1 delta: VIS vs HID [{_mdl}]"))


if e4_out:
    pd.DataFrame(e4_out).to_csv(f"{e4_WORKDIR}/e4_visibility_significance.csv", index=False)
