"""Verify an exported iteration's byte receipts and recompute classification scores."""
import argparse
import hashlib
import json
from pathlib import Path
from .experiment import metrics


def verify(repo, report):
    repo=repo.resolve();report=report.resolve()
    manifest=json.loads((report/'artifact_manifest.json').read_text(encoding='utf-8'))
    for name,receipt in manifest['files'].items():
        p=(repo/name).resolve()
        if repo not in p.parents:
            raise ValueError('Receipt path escapes repository')
        raw=p.read_bytes()
        if len(raw)!=receipt['bytes'] or hashlib.sha256(raw).hexdigest()!=receipt['sha256']:
            raise ValueError('Changed artifact: '+name)
    checked=0
    for path in (report/'experiments').glob('*/metrics.json'):
        predictions=json.loads((path.parent/'predictions.json').read_text(encoding='utf-8'))
        saved=json.loads(path.read_text(encoding='utf-8'))
        for split,result in saved.items():
            actual=metrics([r for r in predictions if r['split']==split])
            if actual!=result:
                raise ValueError('Classification metrics disagree: '+str(path)+' '+split)
            checked+=1
    return dict(hash_and_size_files=len(manifest['files']),recomputed_split_metrics=checked)


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    print(json.dumps(verify(a.repo,a.report)),flush=True)


if __name__=='__main__':main()
