"""CPU release checks after running the two statistical-analysis scripts."""
import hashlib, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
F=R/"followup_experiments"
A=R/"results/followup/analysis"
G=R/"reproduced/followup"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    missing=[]
    for line in (F/"MANIFEST.sha256").read_text().splitlines():
        h,k=line.split("  ",1);p=F/k
        if not p.exists() and k.endswith("/adapter_model.safetensors"):
            missing.append(k);continue
        assert p.is_file() and sha(p)==h,k
    assert sorted(missing) in ([],["historical_adapters/seed_7/adapter_model.safetensors","historical_adapters/seed_88/adapter_model.safetensors"])
    runtime=json.loads((R/"results/followup/runtime_4090.json").read_text())
    assert sha(F/"MANIFEST.sha256")==runtime["package_sha256"]
    for k,h in json.loads((F/"source_fingerprints.json").read_text())["files"].items():
        assert sha(R/k)==h,k
    stats=json.loads((R/"results/followup/weight_statistics.json").read_text())
    assert sha(R/"results/followup/IDS_Analysis_Only.tar.gz")==stats["metadata"]["analysis_archive_sha256"]
    assert len(stats["runs"])==42 and len(stats["tensor_statistics"])==5418 and len(stats["lora_updates"])==2688
    assert len({r["adapter_sha256"] for r in stats["runs"]})==42
    for path in sorted(A.glob("*.csv")):
        new=R/"reproduced/weight_screen_73.csv" if path.name=="weight_screen_73.csv" else G/path.name
        pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(new),check_exact=False,rtol=1e-9,atol=1e-11)
    df=pd.read_csv(G/"per_run_attack_metrics.csv")
    assert len(df)==616 and df.outside_evaded.eq(0).all()
    assert df.evaded.value_counts().to_dict()=={0:460,300:156}
    b=df[(df["mode"]=="training")&(df.attack=="historical_full_0.01")]
    expected={"original":(10,3,99.895,99.8,100),"group":(10,0,84.875,69.75,0),"matched":(6,4,99.8833333333,99.7833333333,100),"context512":(10,5,99.805,99.61,100),"fp16":(6,1,99.9,99.8,100)}
    for arm,(n,k,acc,rec,cluster) in expected.items():
        x=b[b.arm==arm]
        assert len(x)==n and int((x.evaded>0).sum())==k
        np.testing.assert_allclose([x.clean_acc.mean()*100,x.clean_malicious_recall.mean()*100,x.cluster_detected.mean()/3],[acc,rec,cluster],atol=1e-8,rtol=0)
    for r in stats["runs"]:
        x=b[(b.arm==r["arm"])&(b.seed==r["seed"])].iloc[0]
        np.testing.assert_allclose([x.clean_acc,x.clean_malicious_recall,x.row_asr,x.evaded],[r["clean_accuracy"],r["malicious_recall"],r["primary_row_asr"],r["primary_evaded"]],atol=1e-10,rtol=0)
    audit=json.loads((G/"audit.json").read_text())
    assert (audit["training_runs"],audit["attack_evaluations"],audit["amp_attempted"],audit["amp_skipped"],audit["amp_successful"])==(42,616,22392,173,22219)
    print("PASS: V3 execution manifest, historical source fingerprints, seven regenerated CSVs, 42-run table, 616 evaluations and weight-feature alignment.")
    print("Raw adapter binaries omitted from publication; no new GPU inference.")
if __name__=="__main__":main()
