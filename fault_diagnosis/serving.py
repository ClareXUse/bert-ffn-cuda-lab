"""Single-worker local diagnostic service with bounded admission and cooperative cancellation."""
import argparse
import asyncio
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
import threading
import time
import uuid

from .modeling import parse_output, cited_result, visible_input, render_prompt


@dataclass
class Job:
    id: str
    text: str
    timeout: float
    submitted: float = field(default_factory=time.perf_counter)
    stop: threading.Event = field(default_factory=threading.Event)
    events: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=40))
    state: str = 'queued'
    reason: str | None = None

    @property
    def deadline(self):
        return self.submitted + self.timeout


class Manager:
    def __init__(self, backend, queue_limit=8, retained=128, batch_size=1, batch_wait_ms=5):
        self.backend = backend
        self.queue_limit = queue_limit
        self.retained = retained
        self.pending = deque()
        self.jobs = OrderedDict()
        self.wake = asyncio.Event()
        self.closing = False
        self.worker = None
        self.batch_size=batch_size
        self.batch_wait_ms=batch_wait_ms
        if batch_size>1 and not hasattr(backend,'batch'):
            raise ValueError('Backend does not support batching')

    def submit(self, id, text, timeout):
        if self.closing:
            raise OverflowError('service_closing')
        if id in self.jobs:
            raise ValueError('duplicate_request_id')
        if len(self.pending) >= self.queue_limit:
            raise OverflowError('queue_full')
        while len(self.jobs) >= self.retained:
            removable = next((k for k,v in self.jobs.items() if v.state in ('completed','cancelled','timeout','failed')), None)
            if removable is None:
                raise OverflowError('retention_capacity')
            del self.jobs[removable]
        job = Job(id, text, timeout)
        self.jobs[id] = job
        self.pending.append(job)
        self.wake.set()
        return job

    def finish(self, job, state, payload=None):
        job.state = state
        payload=dict(payload or {})
        if state!='completed':payload.pop('diagnosis',None)
        event = dict(event='result', request_id=job.id, state=state,
                     end_to_end_seconds=time.perf_counter()-job.submitted, **payload)
        # <=32 generated token events + one final event fit without dropping a result.
        job.events.put_nowait(event)
        job.text = ''  # Do not retain incident text after completion.

    def cancel(self, id, reason='cancelled'):
        job = self.jobs.get(id)
        if job is None:
            return False
        if job.state in ('completed','cancelled','timeout','failed'):
            return True
        job.reason = reason
        job.stop.set()
        if job.state == 'queued':
            self.pending.remove(job)
            self.finish(job, reason)
        return True

    async def run(self):
        loop = asyncio.get_running_loop()
        while not self.closing:
            if not self.pending:
                self.wake.clear()
                await self.wake.wait()
                continue
            if self.batch_size>1:
                # Windows asyncio's coarse monotonic clock can wake sub-tick timers early.
                # Sleep in a worker thread so the event loop stays responsive and the
                # collection window actually elapses before choosing a batch.
                await asyncio.to_thread(time.sleep,self.batch_wait_ms/1000)
                batch=[]
                while self.pending and len(batch)<self.batch_size:
                    candidate=self.pending.popleft()
                    if time.perf_counter()>=candidate.deadline:self.finish(candidate,'timeout')
                    else:
                        candidate.state='running'
                        batch.append(candidate)
                if batch:await self.run_batch(batch,loop)
                continue
            job = self.pending.popleft()
            if time.perf_counter() >= job.deadline:
                self.finish(job, 'timeout')
                continue
            job.state = 'running'
            queue_seconds = time.perf_counter()-job.submitted
            def emit(event):
                if not job.stop.is_set():
                    loop.call_soon_threadsafe(job.events.put_nowait, dict(event='token', request_id=job.id, **event))
            try:
                # Do not free the single GPU worker until cooperative generation actually exits.
                payload = await asyncio.to_thread(self.backend, job, emit)
                state = job.reason or ('timeout' if time.perf_counter() >= job.deadline else 'completed')
                self.finish(job, state, dict(queue_seconds=queue_seconds, **payload))
            except Exception as exc:
                # A failed request must not poison the queue; backend state is not retried silently.
                self.finish(job, job.reason or 'failed', dict(error=f'{type(exc).__name__}: {exc}', queue_seconds=queue_seconds))

    async def run_batch(self,jobs,loop):
        queue_times={job.id:time.perf_counter()-job.submitted for job in jobs}
        def emit(index,event):
            job=jobs[index]
            if not job.stop.is_set():
                loop.call_soon_threadsafe(job.events.put_nowait,dict(event='token',request_id=job.id,**event))
        try:
            payloads=await asyncio.to_thread(self.backend.batch,jobs,emit)
            for job,payload in zip(jobs,payloads):
                state=job.reason or ('timeout' if time.perf_counter()>=job.deadline else 'completed')
                self.finish(job,state,dict(queue_seconds=queue_times[job.id],batch_size=len(jobs),**payload))
        except Exception as exc:
            for job in jobs:
                self.finish(job,job.reason or 'failed',dict(error=f'{type(exc).__name__}: {exc}',queue_seconds=queue_times[job.id]))

    async def close(self):
        self.closing = True
        for id in list(self.jobs):
            self.cancel(id)
        self.wake.set()
        if self.worker:
            await self.worker


class HFBackend:
    def __init__(self, model_path, adapter=None, input_mode='evidence', merge_adapter=False):
        from .experiment import tokenizer_at, load_model
        self.tokenizer = tokenizer_at(model_path)
        self.model = load_model(model_path, adapter, merge_adapter=merge_adapter)
        self.input_mode=input_mode

    def __call__(self, job, emit):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer
        tokenizer = self.tokenizer
        stamps, output_ids = [], []
        prep = time.perf_counter()
        visible=visible_input(tokenizer,job.text,self.input_mode)
        ids=render_prompt(tokenizer,visible)
        if len(ids)>2016:raise ValueError('Token budget exceeded')
        x = torch.tensor([ids], device='cuda')
        torch.cuda.synchronize()
        start = time.perf_counter()
        class Streamer(BaseStreamer):
            prompt = True
            def put(self, value):
                if self.prompt:
                    self.prompt = False
                    return
                values = value.reshape(-1).tolist()
                now = time.perf_counter()
                for token in values:
                    output_ids.append(token); stamps.append(now)
                    emit(dict(text=tokenizer.decode([token], skip_special_tokens=True), token_index=len(output_ids),
                              elapsed_seconds=now-job.submitted))
            def end(self):
                pass
        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return job.stop.is_set() or time.perf_counter() >= job.deadline
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=32,
                                do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id,
                                streamer=Streamer(), stopping_criteria=StoppingCriteriaList([Stop()]))
        torch.cuda.synchronize()
        end = time.perf_counter()
        raw = tokenizer.decode(output_ids, skip_special_tokens=True)
        category, valid = parse_output(raw)
        result = cited_result(category, job.text, visible)
        return dict(diagnosis=result, json_valid=valid, input_tokens=len(ids), output_tokens=len(output_ids),
                    preprocessing_seconds=start-prep, model_seconds=end-start,
                    ttft_seconds=stamps[0]-job.submitted if stamps else None,
                    prefill_to_first_token_seconds=stamps[0]-start if stamps else None,
                    tpot_seconds=(stamps[-1]-stamps[0])/(len(stamps)-1) if len(stamps)>1 else None,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                    kv_logical_bytes=(len(ids)+max(0,len(output_ids)-1))*36*1024)

    def batch(self,jobs,emit):
        import torch
        from transformers import StoppingCriteria,StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer
        prep=time.perf_counter()
        visible=[visible_input(self.tokenizer,j.text,self.input_mode) for j in jobs]
        ids=[render_prompt(self.tokenizer,text) for text in visible]
        if any(len(row)>2016 for row in ids):raise ValueError('Token budget exceeded')
        width=max(map(len,ids));pad=self.tokenizer.eos_token_id
        x=torch.tensor([[pad]*(width-len(row))+row for row in ids],device='cuda')
        mask=torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in ids],device='cuda')
        outputs=[[] for _ in jobs];stamps=[[] for _ in jobs];done=[False]*len(jobs)
        eos=self.model.generation_config.eos_token_id
        eos=set(eos if isinstance(eos,list) else [eos])
        tokenizer=self.tokenizer
        torch.cuda.synchronize();start=time.perf_counter()
        class Streamer(BaseStreamer):
            prompt=True
            def put(self,value):
                if self.prompt:self.prompt=False;return
                now=time.perf_counter()
                for i,token in enumerate(value.reshape(-1).tolist()):
                    if done[i]:continue
                    if jobs[i].stop.is_set() or now>=jobs[i].deadline:
                        done[i]=True;continue
                    outputs[i].append(token);stamps[i].append(now)
                    emit(i,dict(text=tokenizer.decode([token],skip_special_tokens=True),token_index=len(outputs[i]),elapsed_seconds=now-jobs[i].submitted))
                    if token in eos:done[i]=True
            def end(self):pass
        class Stop(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                now=time.perf_counter()
                return torch.tensor([done[i] or j.stop.is_set() or now>=j.deadline for i,j in enumerate(jobs)],device=input_ids.device)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            self.model.generate(input_ids=x,attention_mask=mask,max_new_tokens=32,do_sample=False,use_cache=True,
                                pad_token_id=pad,streamer=Streamer(),stopping_criteria=StoppingCriteriaList([Stop()]))
        torch.cuda.synchronize();end=time.perf_counter()
        result=[]
        for i,job in enumerate(jobs):
            category,valid=parse_output(tokenizer.decode(outputs[i],skip_special_tokens=True))
            stamp=stamps[i]
            result.append(dict(diagnosis=cited_result(category,job.text,visible[i]),json_valid=valid,
                input_tokens=len(ids[i]),padded_input_tokens=width,output_tokens=len(outputs[i]),
                preprocessing_seconds=start-prep,model_seconds=end-start,shared_batch_metrics=True,
                ttft_seconds=stamp[0]-job.submitted if stamp else None,
                prefill_to_first_token_seconds=stamp[0]-start if stamp else None,
                tpot_seconds=(stamp[-1]-stamp[0])/(len(stamp)-1) if len(stamp)>1 else None,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                kv_logical_bytes=(len(ids[i])+max(0,len(outputs[i])-1))*36*1024,
                batch_kv_upper_bound_bytes=len(jobs)*(width+max(0,max(map(len,outputs))-1))*36*1024))
        return result


class ClassicalBackend:
    def __init__(self, model_path, classifier_path=None):
        from .experiment import tokenizer_at
        self.tokenizer=tokenizer_at(model_path)
        self.classifier=None
        if classifier_path:
            import joblib
            self.classifier=joblib.load(classifier_path)  # Only a trusted local artifact produced by experiment.py.

    def __call__(self, job, emit):
        from .experiment import rule_predict
        start=time.perf_counter()
        text=visible_input(self.tokenizer,job.text)
        prep=time.perf_counter()
        category=str(self.classifier.predict([text])[0]) if self.classifier else rule_predict(text)
        end=time.perf_counter()
        return dict(diagnosis=cited_result(category,job.text,text),json_valid=True,
                    input_tokens=len(self.tokenizer.encode(text,add_special_tokens=False)),output_tokens=0,
                    preprocessing_seconds=prep-start,model_seconds=end-prep,ttft_seconds=None,
                    prefill_to_first_token_seconds=None,tpot_seconds=None,peak_gpu_bytes=None,kv_logical_bytes=0)


def create_app(backend, queue_limit=8,batch_size=1):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field
    manager = Manager(backend, queue_limit,batch_size=batch_size)
    @asynccontextmanager
    async def lifespan(app):
        manager.worker = asyncio.create_task(manager.run())
        yield
        await manager.close()
    app = FastAPI(title='Fault diagnosis research service', lifespan=lifespan)
    app.state.manager = manager
    class Input(BaseModel):
        request_id: str = Field(default_factory=lambda:uuid.uuid4().hex, min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
        incident: str = Field(min_length=1, max_length=100000)
        timeout_seconds: float = Field(default=60, ge=0.05, le=120)
    @app.get('/health')
    async def health():
        return dict(status='ready', queued=len(manager.pending), queue_limit=queue_limit,batch_size=batch_size)
    @app.post('/requests/{id}/cancel')
    async def cancel(id: str):
        if not manager.cancel(id):
            raise HTTPException(404, 'unknown_request_id')
        return dict(request_id=id, cancellation_requested=True)
    @app.post('/diagnose')
    async def diagnose(body: Input, request: Request):
        try:
            job = manager.submit(body.request_id, body.incident, body.timeout_seconds)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        async def stream():
            yield 'data: '+json.dumps(dict(event='accepted',request_id=job.id))+'\n\n'
            try:
                while True:
                    if await request.is_disconnected():
                        manager.cancel(job.id)
                        break
                    if time.perf_counter() >= job.deadline and job.state in ('queued','running'):
                        manager.cancel(job.id, 'timeout')
                    try:
                        event = await asyncio.wait_for(job.events.get(), timeout=.1)
                    except asyncio.TimeoutError:
                        continue
                    yield 'data: '+json.dumps(event, ensure_ascii=False)+'\n\n'
                    if event['event']=='result':
                        break
            finally:
                if job.state in ('queued','running'):
                    manager.cancel(job.id)
        return StreamingResponse(stream(), media_type='text/event-stream', headers={'X-Request-ID':job.id})
    return app


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--adapter')
    p.add_argument('--merge-adapter',action='store_true',help='Merge local LoRA at load time after equivalence validation')
    p.add_argument('--input-mode',choices=['raw','evidence'],default='evidence')
    p.add_argument('--method',choices=['llm','tfidf','rules','short','retrieval-short'],default='llm')
    p.add_argument('--data',help='Frozen local training dataset for retrieval-short')
    p.add_argument('--classifier',help='Trusted local TF-IDF artifact')
    p.add_argument('--batch-size',type=int,choices=[1,2,4],default=1)
    p.add_argument('--port',type=int,default=8765)
    a=p.parse_args()
    if a.merge_adapter and (a.method!='llm' or not a.adapter):p.error('--merge-adapter requires --method llm and --adapter')
    import uvicorn
    if a.method=='tfidf' and not a.classifier:p.error('--classifier required for tfidf')
    if a.method in ('short','retrieval-short'):
        from .short_label import ShortBackend
        from .experiment import load_dataset
        from pathlib import Path
        if a.adapter:p.error('Short-label candidates use the fixed base model')
        if a.method=='retrieval-short' and not a.data:p.error('--data required for retrieval-short')
        rows=load_dataset(Path(a.data))[0] if a.data else []
        backend=ShortBackend(a.model,rows,a.method=='retrieval-short',a.input_mode)
    else:
        backend=HFBackend(a.model,a.adapter,a.input_mode,a.merge_adapter) if a.method=='llm' else ClassicalBackend(a.model,a.classifier if a.method=='tfidf' else None)
    uvicorn.run(create_app(backend,batch_size=a.batch_size), host='127.0.0.1', port=a.port, access_log=False)


if __name__=='__main__':
    main()
