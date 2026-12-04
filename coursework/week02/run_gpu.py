"""Run independent GPU processes; save stdout, stderr and device state unchanged."""
import argparse
import csv
import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SHAPES = {"decode": (1,768), "prefill": (64,768), "long": (256,1024), "tail": (7,769)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("exe", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    warmup,samples,repeats=(3,5,1) if a.smoke else (100,200,3)
    tasks=[(case,mode,repeat) for case in SHAPES for mode in ("base","candidate") for repeat in range(repeats)]
    random.Random(20261204).shuffle(tasks)
    protocol=dict(warmup=warmup,samples=samples,repeats=repeats,seed=20261204,
                  dtype="FP32",block=128,source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  scope="one operation; CUDA events on explicit stream; host wall includes event record and synchronization",
                  order=tasks,started_utc=datetime.now(timezone.utc).isoformat())
    (a.out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    for index,(case,mode,repeat) in enumerate(tasks):
        stem=f"{index:02}-{case}-{mode}-p{repeat}"
        state=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.used,power.draw","--format=csv"],capture_output=True,text=True,check=True)
        (a.out/(stem+".device.csv")).write_text(state.stdout,encoding="utf-8")
        args=[str(a.exe.resolve()),mode,*map(str,SHAPES[case]),str(warmup),str(samples)]
        run=subprocess.run(args,capture_output=True,text=True)
        (a.out/(stem+".csv")).write_text(run.stdout,encoding="utf-8")
        (a.out/(stem+".log")).write_text(run.stderr+f"exit_code={run.returncode}\n",encoding="utf-8")
        run.check_returncode()
        rows=list(csv.DictReader(run.stdout.splitlines()))
        if len(rows)!=samples or any(float(r["max_abs"])>1e-6 for r in rows):
            raise RuntimeError(f"invalid output {stem}")
        print(f"{stem}: {samples} samples, correctness passed",flush=True)
    protocol["completed_utc"]=datetime.now(timezone.utc).isoformat()
    (a.out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__": main()
