"""Compare single/batched greedy outputs on train+dev before keeping batching."""
import argparse
from pathlib import Path
import time
from .experiment import load_dataset
from .serving import HFBackend,Job
from .modeling import prompt_ids
from .data_audit import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    rows,frozen=load_dataset(a.data)
    backend=HFBackend(a.model,input_mode='raw')
    rows=sorted((r for r in rows if r['split'] in ('train','dev')),key=lambda r:len(prompt_ids(backend.tokenizer,r['input'],'raw')))
    # Alternate short and long inputs to exercise left-padding and cache masks.
    order=[]
    while rows:
        order.append(rows.pop(0))
        if rows:order.append(rows.pop(-1))
    references={};records=[]
    for row in order:
        text=[]
        result=backend(Job(row['id'],row['input'],120),lambda e:text.append(e['text']))
        references[row['id']]=dict(text=''.join(text),category=result['diagnosis']['category'],tokens=result['output_tokens'])
    for start in range(0,len(order),4):
        selected=order[start:start+4];texts=[[] for r in selected]
        results=backend.batch([Job(r['id'],r['input'],120) for r in selected],lambda i,e:texts[i].append(e['text']))
        for i,(row,result) in enumerate(zip(selected,results)):
            reference=references[row['id']]
            candidate=dict(text=''.join(texts[i]),category=result['diagnosis']['category'],tokens=result['output_tokens'])
            records.append(dict(id=row['id'],split=row['split'],reference=reference,batch=candidate,exact_match=reference==candidate))
        write_json(a.out/'equivalence.json',dict(freeze=frozen,n=len(records),records=records))
    passed=all(r['exact_match'] for r in records)
    write_json(a.out/'summary.json',dict(n=len(records),exact_matches=sum(r['exact_match'] for r in records),passed=passed,
               criterion='Identical decoded greedy output, category and token count on all 23 train+dev cases; test not used to tune',
               batch_size=4,not_a_benchmark=True))
    print('batch equivalence',sum(r['exact_match'] for r in records),'/',len(records),flush=True)
    if not passed:raise RuntimeError('Batch outputs changed; retain single-request default')


if __name__=='__main__':main()
