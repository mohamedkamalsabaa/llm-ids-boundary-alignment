# Session setup: output hygiene and measurement preconditions
import warnings, logging, os, sys

# A0.1 Silence the per-matmul cast notice
warnings.filterwarnings("ignore", message=".*will be cast.*")
warnings.filterwarnings("ignore", message=".*MatMul8bitLt.*")
for _n in ("bitsandbytes", "bitsandbytes.autograd._functions",
           "bitsandbytes.nn.modules"):
    logging.getLogger(_n).setLevel(logging.ERROR)
os.environ.setdefault("BITSANDBYTES_NOWELCOME", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print("bitsandbytes cast notices suppressed (no effect on computation)")

# A0.2 Record NVML availability for environment provenance only.
try:
    import pynvml
    pynvml.nvmlInit()
    a0_nvml_ok = True
except Exception:
    a0_nvml_ok = False

# A0.3 Record the environment
a0_env = {"python": sys.version.split()[0], "nvml": a0_nvml_ok}
for _mod in ("torch", "transformers", "peft", "bitsandbytes", "sklearn",
             "numpy", "pandas", "scipy"):
    try:
        a0_env[_mod] = __import__(_mod).__version__
    except Exception:
        a0_env[_mod] = "not importable"
try:
    import torch
    if torch.cuda.is_available():
        a0_env["gpu"] = torch.cuda.get_device_name(0)
        a0_env["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        a0_env["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    # The kernel libraries decide reduction order and algorithm selection, so they belong
    a0_env["torch_cuda"] = torch.version.cuda
    a0_env["cudnn"] = torch.backends.cudnn.version()
except Exception:
    pass
try:
    import pynvml
    pynvml.nvmlInit()
    _drv = pynvml.nvmlSystemGetDriverVersion()
    a0_env["driver"] = _drv.decode() if isinstance(_drv, bytes) else _drv
except Exception:
    a0_env["driver"] = "unavailable"

print("\nEnvironment")
for _k, _v in a0_env.items():
    print(f"  {_k:<16} {_v}")
print("\n  These values belong in the reproducibility appendix. Two sweeps of")
print("  the same experiment disagreed on which seeds gave which outcome, so")
print("  the library and driver versions of each run are not incidental")
print("  detail — they are candidate explanations and must be recorded per run.")

os.makedirs("/kaggle/working", exist_ok=True)
import json
with open("/kaggle/working/a0_environment.json", "w") as _f:
    json.dump(a0_env, _f, indent=2)
print(f"\n  Saved -> a0_environment.json")
