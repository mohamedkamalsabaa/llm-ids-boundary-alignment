#!/usr/bin/env python3
"""Validate the archived numerical evidence from a clean checkout."""

import argparse
import os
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
    "paper/verify_evidence.py",
    "paper/build_tables.py",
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
    parser.add_argument("--figures", action="store_true",
                        help="Also render Figures 1–3 with Matplotlib.")
    args = parser.parse_args()
    if args.figures and args.integrity_only:
        parser.error("Select either --integrity-only or --figures.")

    if not __debug__:
        raise RuntimeError("Verification requires assertions to be enabled.")
    verify_manifest()
    if args.integrity_only:
        return

    steps = STEPS + (("paper/render_figures.py",) if args.figures else ())
    for step in steps:
        print(f"\nRunning {step}", flush=True)
        subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT, check=True,
                       env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"})

    print("\nArchived evidence verification completed.", flush=True)


if __name__ == "__main__":
    main()
