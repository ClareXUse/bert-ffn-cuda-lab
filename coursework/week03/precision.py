"""Deterministic twelve-row experiment; no GPU or runtime dependency."""
import argparse
import csv
import json
import math
from pathlib import Path
from fp8 import quantize

MODES = ('fp8', 'threshold', 'fp8_then_threshold')


def transform(x, mode):
    value = quantize(x) if mode != 'threshold' else x
    return 0.0 if mode != 'fp8' and abs(value) < 0.25 else value


def measure(tokens, hidden, mode):
    n = tokens*hidden
    errors, zero, base_zero, changed, input_zero = [], 0, 0, 0, 0
    bands = {}
    for i in range(n):
        x = ((i % 97)-48)/32
        bias = (((i % hidden) % 13)-6)/16
        ref = max(0.0, x+bias)
        value = transform(x, mode)
        out = max(0.0, value+bias)
        error = out-ref
        errors.append(error*error)
        zero += out == 0
        base_zero += ref == 0
        changed += (ref == 0) != (out == 0)
        input_zero += value == 0
        band = 'abs_x_lt_0.25' if abs(x) < 0.25 else ('abs_x_lt_1' if abs(x) < 1 else 'abs_x_ge_1')
        group = bands.setdefault(band, {'n':0, 'squared_errors':[], 'max_abs':0.0, 'zero_state_changes':0})
        group['n'] += 1
        group['squared_errors'].append(error*error)
        group['max_abs'] = max(group['max_abs'], abs(error))
        group['zero_state_changes'] += (ref == 0) != (out == 0)
    summary = {'n':n, 'threshold':0.25, 'max_abs':math.sqrt(max(errors)),
               'rmse':math.sqrt(math.fsum(errors)/n), 'output_zero_rate':zero/n}
    details = {'reference_zero_rate':base_zero/n, 'processed_input_zero_rate':input_zero/n,
               'activation_zero_state_changes':changed, 'bands':{}}
    for band, group in bands.items():
        details['bands'][band] = {k:v for k,v in group.items() if k != 'squared_errors'}
        details['bands'][band]['rmse'] = math.sqrt(math.fsum(group['squared_errors'])/group['n'])
    return summary, details


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shapes', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.shapes.open(encoding='utf-8-sig') as source:
        shapes = list(csv.DictReader(source))
    records, diagnostics = [], []
    for s in shapes:
        for mode in MODES:
            row, detail = measure(int(s['tokens']), int(s['hidden']), mode)
            row = {'case':s['case'], 'tokens':int(s['tokens']), 'hidden':int(s['hidden']), 'path':mode, **row}
            records.append(row)
            diagnostics.append({'case':s['case'], 'path':mode, **detail})
    fields = ['case','tokens','hidden','path','n','threshold','max_abs','rmse','output_zero_rate']
    with (args.out/'precision.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
    (args.out/'error-diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(records,indent=2))


if __name__ == '__main__':
    main()
