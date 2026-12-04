"""Order and leave-one-pair-out diagnostics using the existing measured data."""
import csv
import math
import statistics
from pathlib import Path
from audit_run import summarize,write_csv

ROOT=Path(__file__).resolve().parents[2]

def geometric_mean(values):
    return math.exp(statistics.mean(math.log(v) for v in values))

def main():
    output=[]
    for suite in ('cpu','gpu-isolated','gpu-batch64'):
        directory=ROOT/'reports/week02/audit'/suite
        summarize(directory,check=True)
        with (directory/'process-summary.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        for case in ('decode','prefill','long','tail'):
            for clock in (('us',) if suite=='cpu' else ('device_us','host_wall_us')):
                groups={mode:{int(row['repeat']):float(row[clock+'_p50']) for row in rows if row['case']==case and row['mode']==mode} for mode in ('base','candidate')}
                ratios=[groups['base'][i]/groups['candidate'][i] for i in range(10)]
                leave_one_out=[geometric_mean(ratios[:i]+ratios[i+1:]) for i in range(10)]
                output.append(dict(suite=suite,case=case,clock=clock,pairs=10,
                    ab_pairs=5,ba_pairs=5,ab_geomean=geometric_mean(ratios[::2]),
                    ba_geomean=geometric_mean(ratios[1::2]),
                    leave_one_out_min=min(leave_one_out),leave_one_out_max=max(leave_one_out),
                    pair_ratio_min=min(ratios),pair_ratio_max=max(ratios)))
    destination=ROOT/'reports/week02/review/sensitivity.csv'
    destination.parent.mkdir(parents=True,exist_ok=True)
    write_csv(destination,output)
    print('Wrote order/leave-one-pair-out diagnostics; no new performance measurements')

if __name__=='__main__':main()
