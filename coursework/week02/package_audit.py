"""Preserve original per-process bytes in a verifiable archive; publish a CSV view."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

def sha(data):return hashlib.sha256(data).hexdigest()

def verify(directory):
    manifest=json.loads((directory/'archive-manifest.json').read_text(encoding='utf-8'))
    archive=directory/'raw-processes.zip'
    if sha(archive.read_bytes())!=manifest['archive_sha256']:raise ValueError('archive digest mismatch')
    with zipfile.ZipFile(archive) as z:
        if set(z.namelist())!={r['path'] for r in manifest['files']}:raise ValueError('archive coverage mismatch')
        for row in manifest['files']:
            data=z.read(row['path'])
            if len(data)!=row['bytes'] or sha(data)!=row['sha256']:raise ValueError('raw byte mismatch')
        config=json.loads((directory/'protocol.json').read_text(encoding='utf-8'))
        expected=[]
        for index,task in enumerate(config['order']):
            name=f"{index:03}-{task['case']}-{task['mode']}-p{task['repeat']}.csv"
            for sample in csv.DictReader(io.StringIO(z.read(name).decode('utf-8'))):
                expected.append(dict(**{k:str(v) for k,v in task.items()},batch_ops=str(config['batch_ops']),**sample))
        with (directory/'samples.csv').open(encoding='utf-8',newline='') as f:
            if list(csv.DictReader(f))!=expected:raise ValueError('CSV view differs from original samples')
    if sha((directory/'samples.csv').read_bytes())!=manifest['samples_sha256']:raise ValueError('CSV view digest mismatch')
    print(f"Verified {len(manifest['files'])} archived original files")

def pack(directory):
    config=json.loads((directory/'protocol.json').read_text(encoding='utf-8'))
    if config['state']!='completed':raise ValueError('cannot package incomplete run')
    archive=directory/'raw-processes.zip'
    if archive.exists():raise ValueError('archive already exists; verify instead of overwriting')
    records=[];samples=[]
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for index,task in enumerate(config['order']):
            stem=f"{index:03}-{task['case']}-{task['mode']}-p{task['repeat']}"
            for suffix in ('.csv','.log','.json')+(('.device.json',) if config['kind']=='gpu' else ()):
                p=directory/(stem+suffix);data=p.read_bytes()
                info=zipfile.ZipInfo(p.name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,data);records.append(dict(path=p.name,bytes=len(data),sha256=sha(data)))
                if suffix=='.csv':
                    for row in csv.DictReader(io.StringIO(data.decode('utf-8'))):
                        samples.append(dict(**task,batch_ops=config['batch_ops'],**row))
    with (directory/'samples.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(samples[0]));writer.writeheader();writer.writerows(samples)
    manifest=dict(archive_sha256=sha(archive.read_bytes()),samples_sha256=sha((directory/'samples.csv').read_bytes()),
                  note='samples.csv is a readable concatenation; archive contains original process stdout/stderr/receipts/state bytes',files=records)
    (directory/'archive-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    verify(directory)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--verify',action='store_true');a=p.parse_args()
    (verify if a.verify else pack)(a.directory)
