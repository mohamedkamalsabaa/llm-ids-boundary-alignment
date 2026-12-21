"""Copy the exact archived execution code into a fresh runnable directory."""
import argparse, hashlib, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'followup_experiments'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--historical-adapters',type=Path)
    a=p.parse_args()
    dest=a.dest.resolve()
    if dest.exists(): raise SystemExit('Destination already exists; use a fresh directory.')
    entries=[line.split('  ',1) for line in (ROOT/'MANIFEST.sha256').read_text().splitlines()]
    sources=[]
    for h,n in entries:
        source=ROOT/n
        if n.endswith('/adapter_model.safetensors') and not source.exists():
            if not a.historical_adapters: continue
            source=a.historical_adapters/Path(n).relative_to('historical_adapters')
        if not source.is_file() or sha(source)!=h:
            raise SystemExit('Missing or mismatched input: '+str(source))
        sources.append((h,n,source))
    dest.mkdir(parents=True)
    for h,n,source in sources:
        out=dest/n;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,out)
    manifest=dest/'MANIFEST.sha256'
    if len(sources)==len(entries):
        shutil.copyfile(ROOT/'MANIFEST.sha256',manifest)
        print('Exact execution manifest restored; historical evaluations enabled.')
    else:
        manifest.write_text(''.join(h+'  '+n+'\n' for h,n,_ in sources))
        print('Derived replay manifest: two historical binaries omitted. Do not run historical7/historical88.')
    print('Package SHA-256:',sha(manifest))
    print('Use a new output directory and session.')
if __name__=='__main__':main()
