# Preflight: is this the same experiment as on the RTX 5090?
import hashlib, json, numpy as np, torch

print("=" * 72)
print("STEP 7 — PREFLIGHT: fingerprints against the RTX 5090 session")
print("=" * 72)

PF_REFERENCE = {
    "X_test":  "a5f2745684f50472",
    "y_test":  "d99777cae527bd90",
    "X_train": "699c5d00e266c700",
    "adv":     "00ff43126b8a80ac",
    "surrogate_evasion": 0.300601,
}

def pf_hash(arr):
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]

def pf_adv(rel_delta):
    X = np.asarray(X_test, np.float32)
    sc, _ = ex_feature_scales(X, mode=globals().get("EX_SCALE_MODE", "prop"))
    mk = np.ones(X.shape[1], dtype=bool)
    g = ex_rf_grad_sign_scaled(X, rf_model, mk, sc, rel_delta)
    return ex_fgsm_scaled(X, g, 0.01, mk, X.min(0), X.max(0), sc)

pf = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
print(f"\n  GPU: {pf['gpu']}")

print(f"\n  {'item':<10}{'this session':>20}{'reference':>20}   match")
_data_ok = True
for _k, _arr in (("X_test", X_test), ("y_test", y_test), ("X_train", X_train)):
    _h = pf_hash(_arr); _ok = _h == PF_REFERENCE[_k]; _data_ok &= _ok
    pf[_k] = _h
    print(f"  {_k:<10}{_h:>20}{PF_REFERENCE[_k]:>20}   {'yes' if _ok else 'NO'}")

if not _data_ok:
    # A printed warning does not stop "Run All", and every later result would then be compared
    raise RuntimeError(
        "The data split differs from the reference session: "
        + ", ".join(f"{k} {pf[k]} != {PF_REFERENCE[k]}"
                    for k in ("X_test", "y_test", "X_train") if pf[k] != PF_REFERENCE[k])
        + ". Check the dataset version and the sampling seed in the loading "
          "cell; comparing later results against the reference would "
          "conflate a change of data with the effect under test.")

# The adversarial set: try the calibrated probe step first, then candidates
_tried = []
_candidates = [globals().get("e1_REL_DELTA", 1e-5), 1e-5, 1e-2, 1e-3, 1e-4, 1e-6]
_seen = set()
_match = None
for _rd in _candidates:
    if _rd in _seen: continue
    _seen.add(_rd)
    _Xa = pf_adv(_rd)
    _h = pf_hash(_Xa)
    _tried.append((_rd, _h))
    if _h == PF_REFERENCE["adv"]:
        _match = (_rd, _Xa)
        break

for _rd, _h in _tried:
    print(f"  adv (probe {_rd:.0e}){_h:>14}{PF_REFERENCE['adv']:>20}   "
          f"{'yes' if _h == PF_REFERENCE['adv'] else 'no'}")

if _match:
    e1_REL_DELTA = _match[0]
    _Xa = _match[1]
    _ev = ex_asr_by_class(np.asarray(y_test), rf_model.predict(np.asarray(X_test, np.float32)),
                          rf_model.predict(_Xa))["evasion_asr"]
    pf.update({"adv": PF_REFERENCE["adv"], "rel_delta": e1_REL_DELTA,
               "surrogate_evasion": _ev, "attack_identical": True})
    print(f"\n  adversarial set reproduced exactly with probe step {e1_REL_DELTA:.0e}")
    print(f"  surrogate evasion: {_ev:.6f}  (reference {PF_REFERENCE['surrogate_evasion']})")
    print("\n  Everything upstream of the models is identical to the 5090 session.")
    print("  Any difference A20's hardware check finds is therefore attributable")
    print("  to the GPU and its kernels, not to the data or the attack.")
else:
    pf.update({"attack_identical": False, "rel_delta": globals().get("e1_REL_DELTA")})
    print("\n  [WARNING] no candidate probe step reproduces the reference attack.")
    print("  The data match, so the difference is in the surrogate or the probe")
    print("  step rather than in the inputs. The experiments below can still")
    print("  run — each generates its own attacks and is internally controlled —")
    print("  but any comparison with an earlier session's numbers must say that")
    print("  the adversarial set differs. Set PF_ALLOW_ATTACK_MISMATCH = True")
    print("  to continue deliberately.")
    if not globals().get("PF_ALLOW_ATTACK_MISMATCH", False):
        raise RuntimeError(
            "Adversarial set differs from the registered reference and "
            "PF_ALLOW_ATTACK_MISMATCH is not set. Halting so the difference "
            "is acknowledged rather than absorbed into the results.")

with open("/kaggle/working/preflight_5090.json", "w") as _f:
    json.dump(pf, _f, indent=2)
print(f"\n  Saved -> preflight_5090.json")
