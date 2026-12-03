"""Check FIFO and session dispatch when the evidence lane outlasts a model task."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

import httpx
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.assemble_development import write_json
from agent.evidence_dispatch_probe import event, finish, slow_model, specification
from agent.observability import replay
from agent.ollama_local import DEFAULT_PORT, Ollama
from agent.runtime import ToolTransport
from agent.service import create_app
from agent.task_store import TaskStore, execute
from agent.tasks import source_snapshot


QUEUE_WAIT = 4
TRACE_COUNT = {"field": "kernel_events", "value": 639, "unit": "count"}


class Gate:
    def __init__(self):
        self.entered = Event()
        self.release = Event()

    def hold(self):
        self.entered.set()
        if not self.release.wait(12):
            raise TimeoutError("The probe did not release its paused worker")


class PausedModel:
    def __init__(self, model, gate):
        self.model, self.gate = model, gate

    def admit(self, timeout):
        return self.model.admit(timeout)

    def chat(self, messages, tools, timeout, **options):
        result = self.model.chat(messages, tools, timeout, **options)
        self.gate.hold()
        return result


class PausedTransport:
    def __init__(self, tool, gate):
        self.tool, self.gate = tool, gate

    def invoke(self, name, arguments, timeout):
        self.gate.hold()
        return self.tool.invoke(name, arguments, timeout)


@contextmanager
def http_service(app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            until = time.monotonic() + 10
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
                while not server.started:
                    if not thread.is_alive() or time.monotonic() >= until:
                        raise RuntimeError("Profiler HTTP service did not start")
                    time.sleep(.05)
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("Profiler HTTP service did not stop")


def run(root, policy, model_port, *, real):
    specs = specification()
    specs["model-first"]["budget"]["model_timeout"] = 20
    specs["model-second"]["budget"]["model_timeout"] = 20
    specs["evidence-sm"]["budget"] = {"total_seconds": 30, "tool_timeout": 20}
    roles = ("model-first", "evidence-sm", "model-second")
    first_gate, evidence_gate = Gate(), Gate()
    model = Ollama(port=model_port)
    paths = root, root / "evidence.sqlite", root / "corpus.sqlite"
    transport = ToolTransport(*paths)

    def snapshot():
        return source_snapshot(*paths)

    with TemporaryDirectory(prefix="profiler-lane-dispatch-") as folder:
        store = TaskStore(Path(folder) / "tasks.sqlite")
        task_ids = {}

        def run_model(owner, task):
            selected = PausedModel(model, first_gate) if task == task_ids["model-first"] else model
            return execute(store, owner, task, selected, transport, snapshot, bind_model=True)

        def run_evidence(owner, task):
            return execute(store, owner, task, model, PausedTransport(transport, evidence_gate), snapshot,
                           bind_model=True, evidence_only=True)

        with http_service(create_app(store, transport, run_model, run_evidence_task=run_evidence, queue_policy=policy,
                                     request_limit=300)) as client:
            foreign = client.post("/v1/sessions").raise_for_status().json()["token"]
            client.headers["Authorization"] = "Bearer " + client.post("/v1/sessions").raise_for_status().json()["token"]
            for name in roles:
                reply = client.post("/v1/tasks", json={"request_id": name, "spec": specs[name]})
                task_ids[name] = reply.raise_for_status().json()["task_id"]
            requests = {key: f"/v1/tasks/{value}" for key, value in task_ids.items()}
            isolation = client.get(requests["evidence-sm"], headers={"Authorization": f"Bearer {foreign}"}).status_code
            try:
                client.post(requests["model-first"] + "/resume").raise_for_status()
                if not first_gate.entered.wait(28):
                    raise TimeoutError("First model call did not return its response")
                client.post(requests["evidence-sm"] + "/resume").raise_for_status()
                if not evidence_gate.entered.wait(6):
                    raise TimeoutError("Evidence lane did not start its tool call")
                client.post(requests["model-second"] + "/resume", params={"queue_wait_seconds": QUEUE_WAIT}).raise_for_status()
                first_gate.release.set()
                until = time.monotonic() + QUEUE_WAIT + 2
                while time.monotonic() < until:
                    second = client.get(requests["model-second"]).raise_for_status().json()
                    if second["status"] != "queued":
                        break
                    time.sleep(.05)
                else:
                    raise TimeoutError("Second model task neither started nor reached its queue deadline")
            finally:
                first_gate.release.set()
                evidence_gate.release.set()
            records = finish(client, task_ids)

    return {"policy": policy, "model": "qwen3:32b" if real else "protocol_fixture",
            "queue_limit_seconds": QUEUE_WAIT, "foreign_status": isolation, "receipts": records,
            **verify(records, isolation)}


def verify(records, isolation):
    roles = ("model-first", "evidence-sm", "model-second")
    first, evidence, second = (records[name] for name in roles)
    if isolation != 404 or first["status"] != "answered" or evidence["status"] != "insufficient_evidence":
        raise ValueError("Unexpected session boundary or task outcome")
    proof = evidence["result"]["answer"]["refusal_evidence"]
    if (proof["missing_metrics"] != ["sm_occupancy"] or proof["code"] != "requested_trace_measurement_unavailable"
        or replay(evidence["result"], require_references=True)["metrics"]["model_calls"] != 0):
        raise ValueError("Evidence lane did not preserve its exact refusal")
    for row in (first, second):
        if row["status"] == "answered":
            if (row["result"]["answer"]["claims"][0]["trace_metrics"] != [TRACE_COUNT]
                or replay(row["result"], require_references=True)["metrics"]["model_calls"] != 1):
                raise ValueError("A model task did not preserve the registered kernel count")
    evidence_lease = event(evidence, "started")["id"], event(evidence, "finished")["id"]
    if not evidence_lease[0] < event(first, "finished")["id"] < evidence_lease[1]:
        raise ValueError("The evidence lease did not outlast the first model task")
    if second["status"] == "answered":
        next_decision = event(second, "started")
        if not event(first, "finished")["id"] < next_decision["id"] < evidence_lease[1]:
            raise ValueError("Second model start did not overlap the evidence lease")
        outcome = "parallel"
    elif second["status"] == "failed" and second["result"]["stop_reason"] == "queue_wait_timeout":
        next_decision = event(second, "queue_wait_timeout")
        if not event(first, "finished")["id"] < next_decision["id"] < evidence_lease[1]:
            raise ValueError("Second model deadline did not expire while the model slot was idle")
        outcome = "expired"
    else:
        raise ValueError("Unexpected second model task outcome")
    wait_ms = round((next_decision["at"] - event(second, "dispatch_requested")["at"]) * 1000, 3)
    if (outcome == "parallel") != (0 <= wait_ms <= QUEUE_WAIT * 1000):
        raise ValueError("Model dispatch decision does not agree with the configured queue deadline")
    return {"outcome": outcome, "second_queue_ms": wait_ms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=("fifo", "session-round-robin"), default="fifo")
    parser.add_argument("--expect", choices=("parallel", "expired"), required=True)
    parser.add_argument("--real-model", action="store_true")
    args = parser.parse_args()
    context = nullcontext((DEFAULT_PORT,)) if args.real_model else slow_model()
    with context as model:
        result = run(args.root.resolve(strict=True), args.policy, model[0], real=args.real_model)
    write_json(args.output, result)
    if result["outcome"] != args.expect:
        raise ValueError(f"Expected {args.expect}, observed {result['outcome']}")
    print(f"{args.policy} {result['model']} {result['outcome']} {result['second_queue_ms']} ms")


if __name__ == "__main__":
    main()
