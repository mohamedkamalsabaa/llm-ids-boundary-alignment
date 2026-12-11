"""Verify extracted statistics against authorized raw adapter archive, without GPU."""
import argparse, hashlib, json, re, tarfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load

def main():
    p=argparse.ArgumentParser()
    p.add_argument("adapters", type=Path)
    p.add_argument("--stats", type=Path, default=Path(__file__).resolve().parents[1]/"results/followup/weight_statistics.json")
    a=p.parse_args()
    d=json.loads(a.stats.read_text())
    runs={r["run"]:r for r in d["runs"]}
    tensors={(r["run"],r["tensor"]):r for r in d["tensor_statistics"]}
    updates={(r["run"],r["layer"],r["module"]):r for r in d["lora_updates"]}
    seen=set(); n=0
    def close(x,y): np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-10)
    with tarfile.open(a.adapters) as arc:
        for m in arc:
            if not m.isfile() or not m.name.endswith("/adapter_model.safetensors"): continue
            match=re.search(r"/training/([^/]+/seed_[0-9]+)/trained_adapter/",m.name)
            if not match: continue
            run=match.group(1)
            assert run in runs and run not in seen,run
            data=arc.extractfile(m).read()
            assert hashlib.sha256(data).hexdigest()==runs[run]["adapter_sha256"],run
            z=load(data)
            assert len(z)==129 and sum(v.size for v in z.values())==3411968
            for name,v in z.items():
                r=tensors[run,name]; v=v.astype(np.float64)
                assert np.isfinite(v).all()
                close([v.min(),v.max(),v.mean(),v.std(),np.abs(v).sum(),np.linalg.norm(v.ravel())],
                      [r["min"],r["max"],r["mean"],r["std_population"],r["l1_norm"],r["l2_norm"]])
                n+=1
            norms=[]
            for name,v in z.items():
                if not name.endswith(".lora_A.weight"):continue
                key=re.search(r"layers\.([0-9]+)\.self_attn\.([qkvo]_proj)",name)
                assert key,name
                layer,mod=int(key.group(1)),key.group(2)
                A=v.astype(np.float64);B=z[name.replace(".lora_A.",".lora_B.")].astype(np.float64)
                r=updates[run,layer,mod]
                delta=r["scale"]*np.sqrt(np.trace((B.T@B)@(A@A.T)))
                close(delta,r["delta_frobenius_norm"]);norms.append(delta)
            assert len(norms)==64
            close(np.linalg.norm(norms),runs[run]["lora_delta_total_frobenius"])
            seen.add(run)
            print(run,"verified",flush=True)
    assert seen==set(runs),("Incomplete archive",len(seen),sorted(set(runs)-seen))
    print("PASS:",len(seen),"adapters,",n,"tensor statistics and 64 update norms per adapter.")
if __name__=="__main__":main()
