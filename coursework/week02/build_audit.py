"""Build from committed sources and bind the resulting executable to a receipt.

Run in a VS x64 developer shell; CUDA 12.2 uses VS 2019 on this host.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
COMMON=["coursework/工具/element.cuh","coursework/工具/kernel.cu"]
SOURCES={
    "cpu":["coursework/工具/bench.cpp","coursework/工具/candidate.hpp",*COMMON],
    "gpu":["coursework/week02/gpu_bench.cu",*COMMON],
    "correctness":["coursework/week02/gpu_correctness.cu","coursework/week02/gpu_bench.cu",*COMMON],
}

def sha(data): return hashlib.sha256(data).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("kind",choices=SOURCES);p.add_argument("output",type=Path);a=p.parse_args()
    output=a.output.resolve()
    if output.exists(): raise ValueError("Use a new output path; never overwrite an experiment binary")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    sources={}
    for name in SOURCES[a.kind]:
        raw=(ROOT/name).read_bytes()
        if raw!=subprocess.check_output(["git","show",commit+":"+name],cwd=ROOT):
            raise ValueError("Commit source changes before building: "+name)
        sources[name]=sha(raw)
    digest=sha(json.dumps(sources,sort_keys=True,separators=(",",":")).encode())
    output.parent.mkdir(parents=True,exist_ok=True)
    # NVCC 12.2's Windows linker mishandles absolute non-ASCII output paths.
    # A repository-relative output retains the exact same destination.
    try: output_arg=str(output.relative_to(ROOT))
    except ValueError: output_arg=str(output)
    if a.kind=="cpu":
        cmd=["cl","/nologo","/O2","/EHsc","/std:c++17","/utf-8",SOURCES[a.kind][0],"/Fe:"+output_arg,"/Fo:"+str(Path(output_arg).with_suffix('.obj'))]
    else:
        cmd=["nvcc","-O3","-std=c++17","-arch=sm_86","-Xcompiler","/utf-8","-DWEEK02_SOURCE_COMMIT="+commit,"-DWEEK02_SOURCE_DIGEST="+digest,SOURCES[a.kind][0],"-o",output_arg]
    run=subprocess.run(cmd,cwd=ROOT,capture_output=True)
    log=run.stdout+run.stderr
    output.with_suffix('.build.log').write_bytes(log)
    run.check_returncode()
    receipt=dict(kind=a.kind,source_commit=commit,source_digest=digest,sources=sources,binary=output.name,
                 binary_sha256=sha(output.read_bytes()),command=cmd,completed_utc=datetime.now(timezone.utc).isoformat())
    if a.kind=="gpu":
        info=json.loads(subprocess.check_output([str(output),"--build-info"],text=True))
        if info!={"source_commit":commit,"source_digest":digest}: raise ValueError("embedded build identity mismatch")
    # Keep the command portable; absolute output paths are not published.
    receipt['command']=[v.replace(str(output.parent),'<build-dir>') for v in cmd]
    output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+"\n",encoding='utf-8')
    print(json.dumps({k:receipt[k] for k in ('kind','source_commit','binary_sha256')}))

if __name__=="__main__":main()
