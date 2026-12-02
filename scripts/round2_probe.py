"""One fresh-process BERT timing probe, profile, or cross-precision comparison."""
import argparse
import csv
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import time
from environment import collect
from profile_utils import ffn_ranges, kernel_summary, operator_summary
from round2_analysis import load_probe, trace_gaps
from timing_protocol import PROTOCOL, measure, stage

REVISION='86b5e0934494bd15c9632b12f734a8a67f723594'


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='google-bert/bert-base-uncased')
    p.add_argument('--revision',default=REVISION)
    p.add_argument('--local-files-only',action='store_true')
    p.add_argument('--require-gpu-name',required=True)
    p.add_argument('--mode',choices=['eager','graph','precision','profile'],required=True)
    p.add_argument('--scope',choices=['ffn','encoder'],required=True)
    p.add_argument('--batch',type=int,required=True)
    p.add_argument('--sequence',type=int,required=True)
    p.add_argument('--dtype',choices=['float32','float16'],default='float32')
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--samples',type=int,default=200)
    p.add_argument('--controlled-timing',action='store_true')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--atol',type=float,default=.02)
    p.add_argument('--rtol',type=float,default=.02)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if min(a.batch,a.sequence,a.warmup,a.samples)<1 or a.sequence>512:
        p.error('Positive dimensions and sample counts required; sequence <=512')
    if a.controlled_timing and a.mode not in {'eager','graph'}:
        p.error('Controlled timing applies to eager and graph modes only')
    return a


def controlled_timing(a, torch, fn, ref, meta):
    def check(output):
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(output).all().item())
        error = (output.float() - ref.float()).abs().max().item()
        if not finite:
            raise ValueError("Nonfinite output")
        torch.testing.assert_close(output, ref,
                                   rtol=1e-4 if a.dtype == 'float32' else 1e-2,
                                   atol=1e-5 if a.dtype == 'float32' else 1e-3)
        return {"finite": finite, "repeat_max_abs": error}

    def prepare_mode():
        if a.mode == 'eager':
            invoke = fn
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = fn()

            def invoke():
                graph.replay()
                return graph_output

        meta["pre_measurement_check"] = check(invoke())
        return invoke

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    output = None

    def sample(invoke):
        nonlocal output
        begin = time.perf_counter_ns()
        start.record()
        output = invoke()
        end.record()
        end.synchronize()
        wall_ms = (time.perf_counter_ns() - begin) / 1e6
        return start.elapsed_time(end), wall_ms

    def write_rows(rows):
        with (a.out / 'raw.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['trial', 'gpu_ms', 'wall_ms'])
            writer.writerows(rows)

    measure(meta, prepare_mode, torch.cuda.synchronize, sample, check, write_rows,
            mode=a.mode, warmup=a.warmup, samples=a.samples)


def run(a):
    import torch
    from transformers import BertModel
    if not torch.cuda.is_available() or a.require_gpu_name.lower() not in torch.cuda.get_device_name().lower():
        raise RuntimeError('Required CUDA device unavailable')
    if a.out.exists() and any(a.out.iterdir()):
        raise RuntimeError('Refuse to overwrite nonempty run directory')
    a.out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    meta={'status':'running','args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
          'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
          'source_dirty':bool(subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True).strip()),
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'environment_before':collect(),'started_unix':time.time(),
          'timer':'CUDA event stream interval and synchronized wall; profiler excluded',
          'precision_tolerance_note':'Exploratory elementwise tolerance, not NLP task accuracy or candidate acceptance.'}
    meta['torch_threads']={'intraop':torch.get_num_threads(),'interop':torch.get_num_interop_threads()}
    if a.controlled_timing:
        meta['timing_protocol'] = PROTOCOL
        meta['correctness_note'] = 'Pre/post measurement untimed invocations checked; timed outputs were not inspected.'

    def save():
        (a.out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save()
    try:
        with stage(meta, 'model_and_input_setup') if a.controlled_timing else nullcontext():
            torch.manual_seed(a.seed)
            torch.cuda.manual_seed_all(a.seed)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            # Always load FP32 first for the precision reference; timing uses requested dtype.
            model=BertModel.from_pretrained(a.model,revision=a.revision,local_files_only=a.local_files_only,
                                           attn_implementation='eager',add_pooling_layer=False).eval().cuda()
            source=Path(a.model)/'SOURCE.json'
            local=json.loads(source.read_text()) if source.is_file() else {}
            meta['model_commit']=getattr(model.config,'_commit_hash',None) or local.get('revision')
            if meta['model_commit']!=a.revision:
                raise RuntimeError('Pinned model revision not resolved; local model needs SOURCE.json')
            if source.is_file():
                weights=Path(a.model)/'model.safetensors'
                with weights.open('rb') as f:
                    sha=hashlib.file_digest(f,'sha256').hexdigest()
                meta['weight_sha256']=sha
                if sha!='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3':
                    raise RuntimeError('Weight hash mismatch')
            ids=torch.randint(0,model.config.vocab_size,(a.batch,a.sequence),device='cuda')
            mask=torch.ones_like(ids)
        layer=model.encoder.layer[0]
        with torch.inference_mode():
            with stage(meta, 'common_prepare', encoder_input_capture_invocations=1 + int(a.dtype != 'float32'),
                       reference_invocations=1) if a.controlled_timing else nullcontext():
                captured=[]
                hook=layer.intermediate.register_forward_pre_hook(lambda _m,inputs:captured.append(inputs[0].detach()))
                model(input_ids=ids,attention_mask=mask)
                hook.remove()
                hidden=captured.pop()
                captured.clear()

                def ffn():return layer.output(layer.intermediate(hidden),hidden)
                def encoder():return model(input_ids=ids,attention_mask=mask).last_hidden_state
                fn=ffn if a.scope=='ffn' else encoder
                if a.controlled_timing:
                    model.to(dtype=getattr(torch, a.dtype))
                    if a.dtype != 'float32':
                        hook = layer.intermediate.register_forward_pre_hook(
                            lambda _module, inputs: captured.append(inputs[0].detach()))
                        model(input_ids=ids, attention_mask=mask)
                        hook.remove()
                        hidden = captured.pop()
                    ref = fn().clone()
                    torch.cuda.synchronize()
            if a.controlled_timing:
                controlled_timing(a, torch, fn, ref, meta)
            elif a.mode=='precision':
                ref=fn().float().clone()
                model.half()
                hidden=hidden.half()
                actual=fn().float()
                delta=actual-ref
                finite=bool(torch.isfinite(actual).all().item() and torch.isfinite(ref).all().item())
                bad=(delta.abs()>(a.atol+a.rtol*ref.abs()))
                info={'scope':a.scope,'batch':a.batch,'sequence':a.sequence,
                      'input_note':'FFN uses the same FP32 activation cast to FP16; encoder uses identical token IDs.',
                      'elements':ref.numel(),'finite':finite,'max_abs':delta.abs().max().item(),
                      'rmse':delta.square().mean().sqrt().item(),
                      'relative_l2':(delta.norm()/ref.norm().clamp_min(1e-12)).item(),
                      'atol':a.atol,'rtol':a.rtol,'elements_outside_tolerance':int(bad.sum().item())}
                info['passed']=finite and info['elements_outside_tolerance']==0
                (a.out/'precision.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
                if not info['passed']:raise RuntimeError('Cross-precision tolerance failed; result preserved')
            else:
                dtype=getattr(torch,a.dtype)
                model.to(dtype=dtype)
                # Timing FFN input is captured at the actual precision, as in the original baseline.
                if a.dtype!='float32':
                    hook=layer.intermediate.register_forward_pre_hook(lambda _m,inputs:captured.append(inputs[0].detach()))
                    model(input_ids=ids,attention_mask=mask)
                    hook.remove()
                    hidden=captured.pop()
                ref=fn().clone()
                for _ in range(a.warmup):fn()
                torch.cuda.synchronize()
                if a.mode=='profile':
                    with ffn_ranges(model),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
                        for _ in range(3):
                            with torch.profiler.record_function('round2_'+a.scope):output=fn()
                            prof.step()
                        torch.cuda.synchronize()
                    trace_path=a.out/'trace.json'
                    prof.export_chrome_trace(str(trace_path))
                    trace=json.loads(trace_path.read_text())
                    for name,value in [('gaps',trace_gaps(trace)),('kernels',kernel_summary(trace)),
                                       ('operators',operator_summary(prof))]:
                        (a.out/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
                    meta['trace_bytes']=trace_path.stat().st_size
                    with trace_path.open('rb') as f:meta['trace_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
                else:
                    graph=None
                    if a.mode=='graph':
                        with torch.cuda.graph(graph:=torch.cuda.CUDAGraph()):graph_output=fn()
                        graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(graph_output,ref,rtol=1e-4 if dtype==torch.float32 else 1e-2,
                                                   atol=1e-5 if dtype==torch.float32 else 1e-3)
                        for _ in range(a.warmup):graph.replay()
                        torch.cuda.synchronize()
                    start=torch.cuda.Event(enable_timing=True)
                    end=torch.cuda.Event(enable_timing=True)
                    checks=[]
                    meta['measurement_started_unix']=time.time()
                    with (a.out/'raw.csv').open('w',newline='',encoding='utf-8') as f:
                        writer=csv.DictWriter(f,fieldnames=['trial','gpu_ms','wall_ms'])
                        writer.writeheader()
                        for trial in range(a.samples):
                            begin=time.perf_counter_ns()
                            start.record()
                            if graph is None:output=fn()
                            else:
                                graph.replay()
                                output=graph_output
                            end.record()
                            end.synchronize()
                            wall=(time.perf_counter_ns()-begin)/1e6
                            writer.writerow({'trial':trial,'gpu_ms':start.elapsed_time(end),'wall_ms':wall})
                            if trial in {0,a.samples//2,a.samples-1}:
                                finite=bool(torch.isfinite(output).all().item())
                                err=(output.float()-ref.float()).abs().max().item()
                                checks.append({'trial':trial,'finite':finite,'repeat_max_abs':err})
                                torch.testing.assert_close(output,ref,rtol=1e-4 if dtype==torch.float32 else 1e-2,
                                                           atol=1e-5 if dtype==torch.float32 else 1e-3)
                    meta['measurement_finished_unix']=time.time()
                    meta['checked_trials']=checks
                    meta['correctness_note']='Three selected outputs checked outside timing; not every timed output.'
        meta['status']='completed'
        meta['environment_after']=collect()
        meta['finished_unix']=time.time()
        save()
        if a.mode in ['eager','graph']:
            summary=load_probe(a.out)
            (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'status':meta['status'],'mode':a.mode,'scope':a.scope,'out':str(a.out)}),flush=True)
    except Exception as exc:
        meta.update(status='failed',error_type=type(exc).__name__,error=str(exc),finished_unix=time.time())
        save()
        raise


if __name__=='__main__':run(parse_args())
