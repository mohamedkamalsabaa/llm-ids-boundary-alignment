#!/usr/bin/env python3
"""Validate the archived numerical evidence from a clean checkout."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = (
    "verify_paper.py",
    "statistical_analysis/recompute_audit.py",
    "statistical_analysis/weight_screen.py",
    "verify_release.py",
    "preprocessing_sensitivity/verify_sensitivity.py",
)


def verify_manifest():
    """Check distributed files against the release manifest."""
    entries = (ROOT / "MANIFEST.sha256").read_text().splitlines()
    for entry in entries:
        expected, name = entry.split("  ", 1)
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    print(f"Verified {len(entries)} release files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrity-only", action="store_true",
                        help="Check file hashes without recomputing metrics.")
    args = parser.parse_args()

    if not __debug__:
        raise RuntimeError("Verification requires assertions to be enabled.")
    verify_manifest()
    if args.integrity_only:
        return

    for step in STEPS:
        print(f"\nRunning {step}", flush=True)
        subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT, check=True)

    print("\nArchived evidence verification completed.", flush=True)


if __name__ == "__main__":
    main()
