"""Run public CPU tests without changing the historical execution package."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUP = ROOT / "followup_experiments"


def main():
    sys.path.insert(0, str(FOLLOWUP))
    import test_extension

    files = [FOLLOWUP / "historical_adapters" / f"seed_{seed}" / "adapter_model.safetensors"
             for seed in (7, 88)]
    if not any(path.exists() for path in files):
        # Only this test requires the two omitted adapters. A partial or
        # mismatching pair must still fail the original test.
        cls = test_extension.ExtensionTests
        cls.test_adapter_bytes = unittest.skip(
            "Both historical adapter binaries are external. Configs are checked separately."
        )(cls.test_adapter_bytes)

    tests = unittest.TestSuite()
    for folder, pattern in [(ROOT / "tests", "test_*.py"),
                            (FOLLOWUP, "selftest.py"), (FOLLOWUP, "test_*.py")]:
        tests.addTests(unittest.TestLoader().discover(str(folder), pattern=pattern))
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
