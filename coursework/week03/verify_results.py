"""Recompute CSV via independent integer arithmetic and exhaustive FP8 lookup.

Does not import fp8.py, precision.py or graph_pass.py.
"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    levels=[]
    for code in range(127):
        e,m=divmod(code,8)
        units=m if e==0 else (8+m)*(1<<(e-1))
        levels.append((units,code))
    # All inputs/results are exact multiples of 1/512: no shared encoder.
    quantized={}
    for i in range(97):
        units=(i-48)*16
        best=min(levels,key=lambda pair:(abs(pair[0]-abs(units)),pair[1]%2))
        quantized[i]=best[0]*(-1 if units<0 else 1)
    shapes=list(csv.DictReader((ROOT/'输入/形状.csv').read_text(encoding='utf-8-sig').splitlines()))
    actual=list(csv.DictReader((args.directory/'precision.csv').read_text(encoding='utf-8').splitlines()))
    expected_keys={(s['case'],mode) for s in shapes for mode in ['fp8','threshold','fp8_then_threshold']}
    if len(actual)!=12 or {(r['case'],r['path']) for r in actual}!=expected_keys:
        raise ValueError('incomplete or duplicate twelve-row matrix')
    actual_by_key={(r['case'],r['path']):r for r in actual}
    checked=[]
    for shape in shapes:
        t,h=int(shape['tokens']),int(shape['hidden'])
        n=t*h
        for mode in ['fp8','threshold','fp8_then_threshold']:
            row=actual_by_key[shape['case'],mode]
            max_error,square_sum,zero=0,0,0
            for i in range(n):
                original=(i%97-48)*16
                bias=((i%h)%13-6)*32
                ref=max(0,original+bias)
                q=original if mode=='threshold' else quantized[i%97]
                if mode!='fp8' and abs(q)<128:q=0
                value=max(0,q+bias)
                error=value-ref
                max_error=max(max_error,abs(error));square_sum+=error*error;zero+=value==0
            expected={'max_abs':max_error/512,'rmse':math.sqrt(square_sum/n)/512,'output_zero_rate':zero/n}
            for key,value in expected.items():
                if not math.isclose(float(row[key]),value,rel_tol=1e-14,abs_tol=1e-15):
                    raise ValueError((shape['case'],mode,key,row[key],value))
            if (int(row['tokens']),int(row['hidden']),int(row['n']),float(row['threshold']))!=(t,h,n,.25):
                raise ValueError('shape or threshold mismatch')
            checked.append({'case':shape['case'],'path':mode,**expected})
    audit=json.loads((args.directory/'graph-audit.json').read_text(encoding='utf-8'))
    if [r['fusions'] for r in audit]!=[1,0,0,0] or any(r['second_pass_fusions']!=0 for r in audit):
        raise ValueError('wrong fusion counts')
    print(json.dumps({'status':'passed','independent_precision_rows':len(checked),'rows':checked},indent=2))


if __name__=='__main__':main()
