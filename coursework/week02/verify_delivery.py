"""Verify delivery bytes against the manifest and the Git index or commit."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from audit_run import summarize

ROOT=Path(__file__).resolve().parents[2]
MANIFEST='reports/week02/artifact-manifest.json'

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
    print(f"Verified {len(entries)} delivery entries against Git/worktree and recomputed every process statistic and comparison cell")

if __name__=='__main__':main()
