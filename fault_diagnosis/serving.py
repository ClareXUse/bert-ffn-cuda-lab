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

from .modeling import prompt_ids, parse_output, cited_result, visible_input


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
    def __init__(self, backend, queue_limit=8, retained=128):
        self.backend = backend
        self.queue_limit = queue_limit
        self.retained = retained
        self.pending = deque()
        self.jobs = OrderedDict()
        self.wake = asyncio.Event()
        self.closing = False
        self.worker = None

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

    async def close(self):
        self.closing = True
        for id in list(self.jobs):
            self.cancel(id)
        self.wake.set()
        if self.worker:
            await self.worker


class HFBackend:
    def __init__(self, model_path, adapter=None):
        from .experiment import tokenizer_at, load_model
        self.tokenizer = tokenizer_at(model_path)
        self.model = load_model(model_path, adapter)

    def __call__(self, job, emit):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer
        tokenizer = self.tokenizer
        stamps, output_ids = [], []
        prep = time.perf_counter()
        ids = prompt_ids(tokenizer, job.text)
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
        result = cited_result(category, job.text)
        return dict(diagnosis=result, json_valid=valid, input_tokens=len(ids), output_tokens=len(output_ids),
                    preprocessing_seconds=start-prep, model_seconds=end-start,
                    ttft_seconds=stamps[0]-job.submitted if stamps else None,
                    prefill_to_first_token_seconds=stamps[0]-start if stamps else None,
                    tpot_seconds=(stamps[-1]-stamps[0])/(len(stamps)-1) if len(stamps)>1 else None,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                    kv_logical_bytes=(len(ids)+len(output_ids))*36*1024)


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
        return dict(diagnosis=cited_result(category,job.text),json_valid=True,
                    input_tokens=len(self.tokenizer.encode(text,add_special_tokens=False)),output_tokens=0,
                    preprocessing_seconds=prep-start,model_seconds=end-prep,ttft_seconds=None,
                    prefill_to_first_token_seconds=None,tpot_seconds=None,peak_gpu_bytes=None,kv_logical_bytes=0)


def create_app(backend, queue_limit=8):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field
    manager = Manager(backend, queue_limit)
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
        return dict(status='ready', queued=len(manager.pending), queue_limit=queue_limit)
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
    p.add_argument('--method',choices=['llm','tfidf','rules'],default='llm')
    p.add_argument('--classifier',help='Trusted local TF-IDF artifact')
    p.add_argument('--port',type=int,default=8765)
    a=p.parse_args()
    import uvicorn
    if a.method=='tfidf' and not a.classifier:p.error('--classifier required for tfidf')
    backend=HFBackend(a.model,a.adapter) if a.method=='llm' else ClassicalBackend(a.model,a.classifier if a.method=='tfidf' else None)
    uvicorn.run(create_app(backend), host='127.0.0.1', port=a.port, access_log=False)


if __name__=='__main__':
    main()
