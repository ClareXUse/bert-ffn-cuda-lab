"""Verify delivery bytes against the manifest and the Git index or commit."""
import argparse
import hashlib
import json
import subprocess
import csv
import math
from pathlib import Path
from audit_run import summarize
from audit_protocol import SHAPES

ROOT=Path(__file__).resolve().parents[2]
MANIFEST='reports/week02/artifact-manifest.json'

def check_mentor_note(note,comparison):
    """Check the human-facing CPU table against the recomputed statistics."""
    rows=[line.strip().strip('|').split('|') for line in note.read_text(encoding='utf-8').splitlines() if line.startswith('|')]
    if len(rows)!=6 or any(len(row)!=4 for row in rows):raise ValueError('mentor note must contain the four-shape CPU table')
    with comparison.open(encoding='utf-8',newline='') as f:stats={r['case']:r for r in csv.DictReader(f)}
    shapes={f'{t}×{h}':case for case,(t,h) in SHAPES.items()};seen=set()
    for row in rows[2:]:
        shape,base,candidate,speedup=[v.strip() for v in row]
        if shape not in shapes or shape in seen:raise ValueError('mentor note shape mismatch')
        seen.add(shape);record=stats[shapes[shape]]
        for mode,cell in [('base',base),('candidate',candidate)]:
            values=cell.split('/')
            if len(values)!=2:raise ValueError('mentor note P50/P95 format mismatch')
            for key,value in zip(('p50_median','p95_median'),values):
                if not math.isclose(float(value),float(record[mode+'_'+key]),rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError('mentor note timing differs from raw-data summary')
        actual=float(speedup.removesuffix('×'))
        expected=float(record['base_p50_median'])/float(record['candidate_p50_median'])
        if not math.isfinite(actual) or abs(actual-expected)>0.0005+1e-12:
            raise ValueError('mentor note speedup differs from raw-data summary')

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--index',action='store_true');g.add_argument('--git-ref',default='HEAD');a=p.parse_args()
    manifest_bytes=(ROOT/MANIFEST).read_bytes();manifest=json.loads(manifest_bytes.decode('utf-8'))
    entries=manifest['files']
    if len({e['path'] for e in entries})!=len(entries):raise ValueError('duplicate manifest path')
    prefix=':' if a.index else a.git_ref+':'
    requests=''.join(prefix+e['path']+'\n' for e in entries)+prefix+MANIFEST+'\n'
    result=subprocess.run(['git','cat-file','--batch'],cwd=ROOT,input=requests.encode(),capture_output=True,check=True)
    pos=0
    for entry in [*entries,dict(path=MANIFEST,bytes=len(manifest_bytes),sha256=hashlib.sha256(manifest_bytes).hexdigest())]:
        end=result.stdout.index(b'\n',pos);header=result.stdout[pos:end].split()
        if len(header)!=3 or header[1]!=b'blob':raise ValueError('missing Git blob: '+entry['path'])
        size=int(header[2]);start=end+1;blob=result.stdout[start:start+size];pos=start+size+1
        worktree=(ROOT/entry['path']).read_bytes()
        for label,data in [('Git',blob),('worktree',worktree)]:
            if len(data)!=entry['bytes'] or hashlib.sha256(data).hexdigest()!=entry['sha256']:
                raise ValueError(label+' manifest mismatch: '+entry['path'])
    for name in ('cpu','gpu-isolated','gpu-batch64'):
        summarize(ROOT/'reports/week02/audit'/name,check=True)
    check_mentor_note(ROOT/'reports/week02/IMPLEMENTATION.md',ROOT/'reports/week02/audit/cpu/comparison.csv')
    print(f"Verified {len(entries)} delivery entries against Git/worktree and recomputed every process statistic and comparison cell")
    print('Instructor note CPU table matches the recomputed data (speedups rounded to three decimals)')

if __name__=='__main__':main()
