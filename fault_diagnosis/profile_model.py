"""Capture one local GPU trace; these timings are not formal latency measurements."""
import argparse
from pathlib import Path
import torch
from .experiment import load_dataset, tokenizer_at, load_model, generate
from .modeling import prompt_ids
from .data_audit import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--adapter')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rows,frozen=load_dataset(a.data)
    tokenizer=tokenizer_at(a.model)
    rows=sorted((r for r in rows if r['split']=='train'),key=lambda r:len(prompt_ids(tokenizer,r['input'])))
    row=rows[-1]
    model=load_model(a.model,a.adapter)
    ids=prompt_ids(tokenizer,row['input'])
    generate(model,tokenizer,ids)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True,profile_memory=True,with_stack=False) as prof:
        with torch.profiler.record_function('diagnose.input_evidence'):
            ids=prompt_ids(tokenizer,row['input'])
        with torch.profiler.record_function('diagnose.generate'):
            output,seconds,tokens=generate(model,tokenizer,ids)
    prof.export_chrome_trace(str(a.out/'trace.json'))
    events=[]
    for item in prof.key_averages(group_by_input_shape=True):
        events.append(dict(key=item.key,count=item.count,input_shapes=item.input_shapes,
                           self_cpu_us=item.self_cpu_time_total,cpu_total_us=item.cpu_time_total,
                           self_device_us=item.self_device_time_total,device_total_us=item.device_time_total,
                           self_cpu_memory_bytes=item.self_cpu_memory_usage,self_device_memory_bytes=item.self_device_memory_usage))
    events.sort(key=lambda r:r['self_device_us'],reverse=True)
    write_json(a.out/'operators.json',events)
    write_json(a.out/'run.json',dict(case=row['id'],freeze=frozen,input_tokens=len(ids),output_tokens=tokens,
               raw_output=output,profiled_wall_seconds=seconds,not_a_benchmark=True,
               cuda_events=sum(e.device_type==torch.autograd.DeviceType.CUDA for e in prof.events())))
    print('trace',a.out,'CUDA events',sum(e.device_type==torch.autograd.DeviceType.CUDA for e in prof.events()),flush=True)


if __name__=='__main__':main()
