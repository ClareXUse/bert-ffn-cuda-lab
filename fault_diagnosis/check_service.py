"""Exercise actual loopback HTTP streaming, cancellation and timeout recovery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import uuid
from urllib.parse import urlparse
import requests
from .experiment import load_dataset
from .data_audit import write_json
from .benchmark_service import request


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--url',default='http://127.0.0.1:8765')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if urlparse(a.url).hostname not in ('127.0.0.1','localhost','::1'):p.error('loopback only')
    a.out.mkdir(parents=True,exist_ok=False)
    rows,_=load_dataset(a.data)
    row=max((r for r in rows if r['split']=='train'),key=lambda r:len(r['input']))
    events=[];cancel_response=None
    with requests.Session() as session:
        session.trust_env=False
        id=uuid.uuid4().hex
        with session.post(a.url+'/diagnose',json=dict(request_id=id,incident=row['input']),stream=True,timeout=30) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b'data: '):continue
                event=json.loads(line[6:]);event.pop('diagnosis',None);events.append(event)
                if event['event']=='token' and cancel_response is None:
                    cancelled=session.post(a.url+'/requests/'+id+'/cancel',timeout=5)
                    cancel_response=dict(status=cancelled.status_code,body=cancelled.json())
                if event['event']=='result':break
        if cancel_response is None:raise RuntimeError('No token observed: use the LLM service for this check')
        if not events or events[-1].get('state')!='cancelled':raise RuntimeError('Active cancellation not observed')
    timed=request(a.url,row,timeout=.05)
    if timed.get('server',{}).get('state')!='timeout':raise RuntimeError('Timeout not observed')
    barrier=threading.Barrier(16)
    def burst(_):barrier.wait();return request(a.url,row)
    with ThreadPoolExecutor(max_workers=16) as pool:burst_records=list(pool.map(burst,range(16)))
    rejected=sum(r.get('http_status')==429 for r in burst_records)
    if not rejected:raise RuntimeError('Burst did not exercise backpressure')
    recovered=request(a.url,row)
    if recovered.get('server',{}).get('state')!='completed':raise RuntimeError('Post-failure recovery failed')
    write_json(a.out/'checks.json',dict(case=row['id'],active_cancel=dict(response=cancel_response,events=events),
                                      timeout=timed,burst=burst_records,rejected_429=rejected,recovery=recovered))
    print('active cancel, timeout, burst 429 and recovery passed; rejected',rejected,flush=True)


if __name__=='__main__':main()
