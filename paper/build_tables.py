"""Export the six manuscript tables from archived records on CPU.

The distributed CSVs are read-only references. All regenerated files go into
reproduced/tables. Numeric columns retain more precision than the typeset paper.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "results/session1_main"
REF = ROOT / "paper/tables"
OUT = ROOT / "reproduced/tables"


def transfer():
    """Keep individual random draws and RF seeds underlying the printed ranges."""
    frame = pd.read_csv(ROOT / "results/session2_defence/a26_window_random_and_sets.csv")
    return frame[["attack", "kind", "surrogate_evasion", "evasion_vulnerable",
                  "flips_vulnerable", "evasion_robust"]].rename(columns={
        "surrogate_evasion": "surrogate_asr", "evasion_vulnerable": "target_asr",
        "flips_vulnerable": "evaded", "evasion_robust": "other_asr",
    })


def collisions():
    frame = pd.read_csv(ROOT / "preprocessing_sensitivity/results/collision_sensitivity.csv")
    use = ((frame.stage == "tokenized") & (frame.scope == "all_test")
           & frame.configuration.isin(["reference", "alternate_order"]))
    data = frame.loc[use].copy()
    assert data.test_rows.eq(2000).all()
    assert not data.duplicated(["dataset", "tokenizer", "configuration"]).any()
    data["merge_rows_pct"] = 100 * data.rows_in_new_merge_groups / data.test_rows
    return data[["dataset", "tokenizer", "configuration", "unique_inputs",
                 "merge_rows_pct", "new_train_overlap_rows"]]


def visibility():
    def load(name):
        return json.loads((MAIN / name).read_text(encoding="utf-8"))

    rows = []
    for dataset, tag in [("N-BaIoT", "nb"), ("CICIoT2023", "cic"), ("RT-IoT2022", "rt")]:
        if tag == "rt":
            recorded = load("a10b_summary.json")
            probes = recorded["per_model_visibility"]
            acc = [recorded[key]["ceiling"] for key in ("full_space", "visible_space")]
        else:
            probes = load(f"e1_visibility_{tag}.json")["per_model"]
            source = "a5_visible_surrogate.json" if tag == "nb" else "a5c_visible_surrogate_cic.json"
            acc = [s["acc"] for s in load(source)["signal_by_subset"][:2]]
        first = probes["LLaMA-3.2-1B"]
        total = first["n_features_total"]
        row = dict(dataset=dataset, features=total, serialized=first["n_features_prompt"])
        for name, model in [("llama", "LLaMA-3.2-1B"), ("qwen", "Qwen2.5-0.5B")]:
            for field in ("min", "median", "max"):
                key = "visible_" + field
                if name == "qwen":
                    assert probes[model][key] == probes["Qwen2.5-1.5B"][key]
                row[f"{name}_{field}"] = probes[model][key]
        row["vis"] = min(p["visible_min"] for p in probes.values())
        row["hid"] = total - max(p["visible_max"] for p in probes.values())
        row["rf_all"], row["rf_vis"] = acc
        rows.append(row)
    return pd.DataFrame(rows)


def budgets():
    absolute = pd.read_csv(MAIN / "absolute_fgsm_reported_models.csv")
    overlap = pd.read_csv(MAIN / "fgsm_flip_overlap.csv").set_index("model")
    prop = pd.read_csv(MAIN / "e1_context_decomposition_nb.csv")
    fgsm = prop[(prop.attack == "FGSM") & prop.eps.isin([0.01, 0.05, 0.10])]
    worst = fgsm.groupby(["model", "variant"]).delta.min().unstack()
    # The overlap record gives the intersection and its share of the RF flips.
    nonzero = overlap.loc[overlap.frac_of_RF_flips > 0]
    rf_counts = nonzero.overlap_with_RF / nonzero.frac_of_RF_flips
    assert rf_counts.nunique() == 1
    rows = []
    for model in ["RF", *overlap.index]:
        delta = absolute[model + "_adv"] - absolute[model + "_clean"]
        assert np.allclose(delta, delta.iloc[0])
        key = "RandomForest" if model == "RF" else model
        rows.append(dict(
            model=model, absolute_delta=delta.iloc[0],
            absolute_flips=int(rf_counts.iloc[0] if model == "RF" else overlap.at[model, "flips"]),
            absolute_jaccard=np.nan if model == "RF" else overlap.at[model, "jaccard"],
            **{f"proportional_{k.lower()}_delta": worst.at[key, k] for k in ("ALL", "VIS", "HID")},
        ))
    return pd.DataFrame(rows)


def detection():
    data = pd.read_csv(ROOT / "results/followup/analysis/per_run_attack_metrics.csv")
    runs = data[(data["mode"] == "training") & (data.attack == "historical_full_0.01")]
    assert len(runs) == 42 and not runs.duplicated(["arm", "seed"]).any()
    rows = []
    for arm in ["original", "group", "matched", "context512", "fp16"]:
        group = runs[runs.arm == arm]
        row = dict(arm=arm, runs=len(group))
        for name, values in [
            ("clean_accuracy", group.clean_acc),
            ("clean_recall", group.clean_malicious_recall),
            ("attacked_recall", 1 - group.attacked_miss_rate),
        ]:
            row[name + "_pct"] = values.mean() * 100
            row[name + "_sd_pp"] = 0.0 if values.nunique() == 1 else values.std(ddof=1) * 100
        row["group_accuracy_pct"] = 100 * group.clean_group_macro_accuracy.mean()
        row["mean_asr_pct"] = 100 * group.row_asr.mean()
        row["nonzero_runs"] = int((group.evaded > 0).sum())
        row["clean_cluster_recall_pct"] = 100 * (1 - group.cluster_clean_miss_rate.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def agreement():
    frame = pd.read_csv(MAIN / "a12_three_corpus_table.csv")
    frame["jaccard_flips"] = frame.flips_shared / (
        frame.flips_surrogate + frame.flips_model - frame.flips_shared
    )
    return frame[["dataset", "model", "agreement_clean", "kappa_clean",
                  "flips_surrogate", "flips_model", "jaccard_flips"]]


TABLES = [
    ("01_transfer", transfer, 14), ("02_collisions", collisions, 12),
    ("03_visibility", visibility, 3), ("04_budgets", budgets, 4),
    ("05_detection", detection, 5), ("06_agreement", agreement, 9),
]


def main():
    if not __debug__:
        raise SystemExit("Enable assertions to check the exports.")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, compute, count in TABLES:
        filename = f"table_{name}.csv"
        table = compute().reset_index(drop=True)
        assert len(table) == count, filename
        table.to_csv(OUT / filename, index=False, float_format="%.12g", lineterminator="\n")
        pd.testing.assert_frame_equal(
            pd.read_csv(OUT / filename), pd.read_csv(REF / filename),
            check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-10, obj=filename,
        )
    print("PASS: Tables 1–6 agree with the distributed CSVs.")


if __name__ == "__main__":
    main()
