"""HTTP latency measurements, separate from profiler runs and quality evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
import uuid
from urllib.parse import urlparse
import requests
from .experiment import load_dataset, tokenizer_at
from .modeling import prompt_ids
from .data_audit import write_json, write_jsonl


def request(url,row,timeout=60):
    start=time.perf_counter(); first=None; result=None; count=0
    id=uuid.uuid4().hex
    try:
        if urlparse(url).hostname not in ('127.0.0.1','localhost','::1'):
            raise ValueError('This private replay runner only permits loopback')
        session=requests.Session()
        session.trust_env=False
        with session, session.post(url+'/diagnose',json=dict(request_id=id,incident=row['input'],timeout_seconds=timeout),
                           stream=True,timeout=(5,timeout+10)) as response:
            status=response.status_code
            if status!=200:return dict(id=id,case=row['id'],http_status=status,error=response.text,client_seconds=time.perf_counter()-start)
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b'data: '):continue
                event=json.loads(line[6:])
                if event['event']=='token':
                    count+=1
                    if first is None:first=time.perf_counter()-start
                elif event['event']=='result':result=event
        if result is None:raise RuntimeError('SSE ended without result')
        # No raw incident or extracted quotations in public performance records.
        result.pop('diagnosis',None)
        return dict(id=id,case=row['id'],http_status=status,client_seconds=time.perf_counter()-start,
                    client_ttft_seconds=first,streamed_tokens=count,server=result)
    except Exception as exc:
        return dict(id=id,case=row['id'],error=f'{type(exc).__name__}: {exc}',client_seconds=time.perf_counter()-start)


def distribution(values):
    values=sorted(x for x in values if x is not None)
    if not values:return None
    import math
    return dict(n=len(values),p50=statistics.median(values),p95=values[max(0,math.ceil(.95*len(values))-1)],
                minimum=values[0],maximum=values[-1],mean=statistics.mean(values))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--url',default='http://127.0.0.1:8765')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--input-mode',choices=['raw','evidence'],default='evidence')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rows,frozen=load_dataset(a.data)
    tok=tokenizer_at(a.model)
    train=sorted((r for r in rows if r['split']=='train'),key=lambda r:(len(prompt_ids(tok,r['input'])),r['id']))
    workload=[train[0],train[len(train)//2],train[-1]]
    write_json(a.out/'workload.json',dict(freeze=frozen,ids=[r['id'] for r in workload],
               input_mode=a.input_mode,prompt_tokens=[len(prompt_ids(tok,r['input'],a.input_mode)) for r in workload],
               pattern='closed-loop 3 train cases x 12 cycles =36 requests per concurrency; 3 warmups; no profiler',concurrency=[1,2,4]))
    warmups=[request(a.url,r) for r in workload]
    write_jsonl(a.out/'warmups.jsonl',warmups)
    if any(r.get('server',{}).get('state')!='completed' for r in warmups):raise RuntimeError('Warmup failed')
    all_records=[];summaries=[]
    for concurrency in (1,2,4):
        start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            records=list(pool.map(lambda r:request(a.url,r),workload*12))
        seconds=time.perf_counter()-start
        for r in records:r['concurrency']=concurrency
        all_records.extend(records);write_jsonl(a.out/'requests.jsonl',all_records)
        success=[r for r in records if r.get('server',{}).get('state')=='completed']
        result=dict(concurrency=concurrency,n=len(records),completed=len(success),failures=len(records)-len(success),
                    wall_seconds=seconds,requests_per_second=len(success)/seconds,
                    client_latency_seconds=distribution(r['client_seconds'] for r in records),
                    client_ttft_seconds=distribution(r.get('client_ttft_seconds') for r in success))
        for key in ('queue_seconds','model_seconds','preprocessing_seconds','ttft_seconds','tpot_seconds',
                    'prefill_to_first_token_seconds','peak_gpu_bytes','kv_logical_bytes','input_tokens','output_tokens'):
            result[key]=distribution(r['server'].get(key) for r in success)
        summaries.append(result);write_json(a.out/'summary.json',summaries)
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
