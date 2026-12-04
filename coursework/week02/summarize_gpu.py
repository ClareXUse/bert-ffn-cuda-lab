"""Validate each independent process, then summarize process-level quantiles."""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
from summarize import percentile

def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument("directory",type=Path); a=p.parse_args()
    config=json.loads((a.directory/"protocol.json").read_text())
    if "completed_utc" not in config: raise ValueError("incomplete run")
    groups=defaultdict(list); processes=[]
    for index,(case,mode,repeat) in enumerate(config["order"]):
        stem=f"{index:02}-{case}-{mode}-p{repeat}"
        with (a.directory/(stem+".csv")).open() as f: rows=list(csv.DictReader(f))
        if len(rows)!=config["samples"] or {int(r["trial"]) for r in rows}!=set(range(config["samples"])):
            raise ValueError(stem+": sample mismatch")
        if not (a.directory/(stem+".log")).read_text().endswith("exit_code=0\n"):
            raise ValueError(stem+": process failed")
        record=dict(case=case,mode=mode,process=repeat,samples=len(rows))
        error_field="process_max_abs" if "process_max_abs" in rows[0] else "max_abs"
        for field in ("device_us","host_wall_us",error_field):
            values=[float(r[field]) for r in rows]
            if any(not math.isfinite(x) or x<0 for x in values): raise ValueError(stem)
            if field==error_field:
                if max(values)>1e-6: raise ValueError(stem+": correctness failed")
                record[field]=max(values)
            else:
                if min(values)<=0: raise ValueError(stem+": nonpositive time")
                record[field+"_p50"]=percentile(values,.5)
                record[field+"_p95"]=percentile(values,.95)
        processes.append(record); groups[case,mode].append(record)
    write(a.directory/"process-summary.csv",processes)
    comparison=[]
    for case in ("decode","prefill","long","tail"):
        record=dict(case=case,processes_per_mode=config["repeats"])
        for clock in ("device_us","host_wall_us"):
            medians={}
            for mode in ("base","candidate"):
                group=groups[case,mode]
                if len(group)!=config["repeats"] or len({r["process"] for r in group})!=len(group):
                    raise ValueError("process mismatch")
                times=[r[clock+"_p50"] for r in group]
                medians[mode]=statistics.median(times)
                record[mode+"_"+clock+"_p50_median"]=medians[mode]
                record[mode+"_"+clock+"_p50_min"]=min(times)
                record[mode+"_"+clock+"_p50_max"]=max(times)
                record[mode+"_"+clock+"_p95_median"]=statistics.median(r[clock+"_p95"] for r in group)
            record[clock+"_speedup"]=medians["base"]/medians["candidate"]
        comparison.append(record)
    write(a.directory/"comparison.csv",comparison)
    print(f"Validated {len(processes)} independent processes")

if __name__=="__main__": main()
