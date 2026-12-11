# Required external artifacts
import os, glob, json
import pandas as pd

print("=" * 72)
print("STEP 5 — required external artefacts")
print("=" * 72)

ART = {}

# The seed sweep: which seeds produced which outcome
_a13_candidates = ["/kaggle/working/a13_seed_distribution.csv"] + sorted(
    glob.glob("/kaggle/input/**/a13_seed_distribution.csv", recursive=True))
a13_df = None
for _p in _a13_candidates:
    if os.path.isfile(_p):
        a13_df = pd.read_csv(_p)
        ART["a13_source"] = _p
        break

if a13_df is not None:
    _rob = sorted(a13_df[a13_df.robust].seed.astype(int))
    _vul = sorted(a13_df[~a13_df.robust].seed.astype(int))
    print(f"\n  seed sweep : {ART['a13_source']}")
    print(f"    robust     {_rob}")
    print(f"    vulnerable {_vul}")
    ART["seeds_robust"], ART["seeds_vulnerable"] = _rob, _vul
else:
    print("\n  seed sweep : NOT FOUND")
    print("    A21 and A22 need to know which seed produced which outcome.")
    print("    Copy a13_seed_distribution.csv from the earlier run into")
    print("    /kaggle/working, or attach the results bundle as an input.")
    print("    Without it those two cells are disabled: a robust seed")
    print("    hard-coded here would have no traceable source.")

# What can run
ART["can_run"] = {
    "A21 (attack validity)":      a13_df is not None,
    "A22 (robust determinism)":   a13_df is not None,
    "A24 (feature attribution)":  a13_df is not None,
}
print("\n  " + "-" * 68)
for _k, _v in ART["can_run"].items():
    print(f"  {'RUN ' if _v else 'SKIP'}  {_k}")
print("  " + "-" * 68)
if not any(ART["can_run"].values()):
    raise RuntimeError(
        "No experiment in this notebook can run: neither the seed sweep nor "
        "the saved adapters were found. Upload the earlier run's results "
        "bundle before continuing.")
with open("/kaggle/working/artifact_check.json", "w") as _f:
    json.dump({k: v for k, v in ART.items() if k != "a13_df"}, _f, indent=2,
              default=str)
print(f"\n  Saved -> artifact_check.json")
