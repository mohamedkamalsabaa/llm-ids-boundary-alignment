"""Cross-check the public run inventory and the manuscript exports."""
import csv
import json
import tarfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ArtifactTest(unittest.TestCase):
    def test_run_inventory(self):
        index = read_csv("RUN_EVIDENCE_INDEX.csv")
        metrics = read_csv("results/followup/analysis/per_run_attack_metrics.csv")

        def key(row):
            return row["mode"], row["arm"], row["seed"]

        counts = Counter(map(key, metrics))
        self.assertEqual(len(index), 44)
        self.assertEqual(len(set(map(key, index))), 44)
        self.assertEqual(len({(key(row), row["attack"]) for row in metrics}), 616)
        self.assertEqual(counts, {key(row): int(row["attack_records"]) for row in index})
        with tarfile.open(ROOT / "results/followup/IDS_Analysis_Only.tar.gz") as archive:
            members = {m.name for m in archive if m.isfile()}
        for row in index:
            for field in ("config", "metrics", "predictions", "completion"):
                self.assertIn(row[field], members)

    def test_adapter_configs(self):
        for seed in (7, 88):
            path = ROOT / f"followup_experiments/historical_adapters/seed_{seed}/adapter_config.json"
            config = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(config["r"], 16)
            self.assertIn("1b-instruct", config["base_model_name_or_path"])

    def test_detection_table(self):
        rows = read_csv("paper/tables/table_05_detection.csv")
        self.assertEqual(sum(int(row["runs"]) for row in rows), 42)
        self.assertEqual([int(row["nonzero_runs"]) for row in rows], [3, 0, 4, 5, 1])
        for row, expected in zip(rows, (90.8, 69.75, 79.783, 84.61, 94.8)):
            self.assertAlmostEqual(float(row["attacked_recall_pct"]), expected, places=3)

    def test_eligible_input_changes(self):
        rows = read_csv("results/followup/analysis/per_run_attack_metrics.csv")
        counts = Counter((int(r["changed_eligible"]) > 0, int(r["evaded"])) for r in rows)
        self.assertEqual(counts, {(False, 0): 304, (True, 0): 156, (True, 300): 156})


if __name__ == "__main__":
    unittest.main()
