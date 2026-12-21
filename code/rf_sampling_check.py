"""Replay the five-seed RF experiment using the original N-BaIoT corpus."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "representation_audit" / "results"
SEEDS = (42, 123, 7, 99, 2024)
SAMPLE_PER_CLASS = 5000
METADATA_FILES = {"data_summary.csv", "device_info.csv", "features.csv"}


def corpus_files(data):
    """Validate source order and content against the provenance manifest."""
    records = json.loads((AUDIT / "source_manifest.json").read_text())
    files = sorted(
        path for path in data.rglob("*.csv")
        if path.name not in METADATA_FILES
    )
    if len(files) != len(records):
        raise ValueError("Source file count differs from the recorded corpus.")

    for path, record in zip(files, records):
        if path.relative_to(data).as_posix() != record["path"]:
            raise ValueError(f"Unexpected source path: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Source checksum differs: {path}")

    sizes = np.array([record["rows"] for record in records])
    labels = np.repeat([record["label"] for record in records], sizes)
    return files, sizes, labels


def sample_indices(labels, seed):
    """Match the original sampling and permutation order."""
    rng = np.random.RandomState(seed)
    benign = rng.choice(
        np.flatnonzero(labels == 0), SAMPLE_PER_CLASS, replace=False
    )
    malicious = rng.choice(
        np.flatnonzero(labels == 1), SAMPLE_PER_CLASS, replace=False
    )
    return rng.permutation(np.concatenate((benign, malicious)))


def load_samples(files, sizes, labels):
    """Read one source file at a time to avoid loading the entire corpus."""
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    samples = [
        (sample_indices(labels, seed),
         np.empty((2 * SAMPLE_PER_CLASS, 115), dtype=np.float32))
        for seed in SEEDS
    ]
    columns = None
    for i, path in enumerate(files):
        frame = pd.read_csv(path)
        if frame.shape != (sizes[i], 115):
            raise ValueError(f"Unexpected source shape: {path}")
        if columns is None:
            columns = list(frame.columns)
        elif list(frame.columns) != columns:
            raise ValueError(f"Unexpected feature order: {path}")
        values = frame.to_numpy(dtype=np.float32)
        for indices, output in samples:
            selected = (indices >= starts[i]) & (indices < starts[i] + sizes[i])
            output[selected] = values[indices[selected] - starts[i]]
    return samples


def check_reference_split(x_train, x_test, y_test):
    """Verify the seed-42 reconstruction before fitting."""
    expected = json.loads((AUDIT / "reconstruction.json").read_text())["hashes"]
    for name, array in (
        ("X_train", x_train), ("X_test", x_test), ("y_test", y_test)
    ):
        actual = hashlib.sha256(
            np.ascontiguousarray(array, dtype=np.float32).tobytes()
        ).hexdigest()
        if actual != expected[name]:
            raise ValueError(f"Seed-42 split fingerprint differs: {name}")


def evaluate(seed, features, labels):
    """Fit the original RF recipe on the stratified 60/20/20 split."""
    x_pool, x_test, y_pool, y_test = train_test_split(
        features, labels, test_size=0.20, stratify=labels, random_state=seed
    )
    x_train, _, y_train, _ = train_test_split(
        x_pool, y_pool, test_size=0.25, stratify=y_pool, random_state=seed
    )
    if seed == 42:
        check_reference_split(x_train, x_test, y_test)
    model = RandomForestClassifier(
        n_estimators=100, random_state=seed, n_jobs=-1
    )
    model.fit(x_train, y_train)
    return {"sampling_seed": seed, "accuracy": float(model.score(x_test, y_test))}


def summarize(rows):
    """Report sample standard deviation and the clipped Student t interval."""
    values = np.array([row["accuracy"] for row in rows])
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half_width = float(t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values)))
    return {
        "rows": rows,
        "mean": mean,
        "sample_sd": sd,
        "clipped_t_interval": [
            max(0.0, mean - half_width), min(1.0, mean + half_width)
        ],
        "note": "Fresh replay of the historical sampling protocol."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    files, sizes, labels = corpus_files(args.data)
    samples = load_samples(files, sizes, labels)
    rows = [
        evaluate(seed, features, labels[indices])
        for seed, (indices, features) in zip(SEEDS, samples)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summarize(rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
