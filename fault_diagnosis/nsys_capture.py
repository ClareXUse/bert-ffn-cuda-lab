"""One warmed GPU request bracketed by CUDA profiler API and phase NVTX ranges."""
import argparse
import functools
from pathlib import Path
import torch
from .experiment import load_dataset,tokenizer_at,load_model,generate
from .modeling import prompt_ids
from .data_audit import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--adapter',help='Trusted local selected LoRA checkpoint')
    p.add_argument('--merge-adapter',action='store_true')
    p.add_argument('--input-mode',choices=['raw','evidence'],default='raw')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rows,frozen=load_dataset(a.data);tokenizer=tokenizer_at(a.model)
    row=max((r for r in rows if r['split']=='train'),key=lambda r:len(prompt_ids(tokenizer,r['input'])))
    model=load_model(a.model,a.adapter,merge_adapter=a.merge_adapter)
    ids=prompt_ids(tokenizer,row['input'],a.input_mode)
    generate(model,tokenizer,ids)
    original=model.forward
    @functools.wraps(original)
    def forward(*args,**kwargs):
        x=kwargs.get('input_ids',args[0] if args else None)
        name='prefill' if x is not None and x.shape[1]>1 else 'decode'
        torch.cuda.nvtx.range_push(name)
        try:return original(*args,**kwargs)
        finally:torch.cuda.nvtx.range_pop()
    model.forward=forward
    torch.cuda.synchronize();torch.cuda.profiler.start()
    torch.cuda.nvtx.range_push('diagnosis_request')
    try:output,seconds,tokens=generate(model,tokenizer,ids)
    finally:
        torch.cuda.synchronize();torch.cuda.nvtx.range_pop();torch.cuda.profiler.stop()
    write_json(a.out,dict(case=row['id'],input_mode=a.input_mode,input_tokens=len(ids),output_tokens=tokens,
                         adapter=a.adapter,merge_adapter=a.merge_adapter,
                         output=output,profiled_seconds=seconds,not_a_benchmark=True,freeze=frozen))
    print('Nsight capture workload completed',flush=True)


if __name__=='__main__':main()
