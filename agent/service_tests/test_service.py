from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from agent.corpus import digest, update
from agent.model_outage_probe import RUN
from agent.ollama_local import ModelFailure
from agent.runtime import ToolTransport
from agent.service import MAX_BODY, create_app, main
from agent.task_store import TaskError, TaskSpec, TaskStore, execute
from agent.telemetry import telemetry_file


class ServiceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.store = TaskStore(self.path / "tasks.sqlite")

    def client(self, *, transport=None, worker=None, rate=120, stream_seconds=.05, reuse=False, evidence_worker=None):
        app = create_app(self.store, transport, worker, request_limit=rate, stream_seconds=stream_seconds,
                         reuse_tool_workers=reuse, run_evidence_task=evidence_worker)
        return TestClient(app, base_url="http://127.0.0.1:8765")

    def auth(self, client):
        reply = client.post("/v1/sessions")
        self.assertEqual(reply.status_code, 201)
        self.assertEqual(reply.headers["Cache-Control"], "no-store")
        return {"Authorization": "Bearer " + reply.json()["token"]}

    def new_task(self, client, auth, request_id="t"):
        payload = {"request_id": request_id, "spec": {"question": "Explain CUDA Graphs", "budget": {"max_tools": 2}}}
        response = client.post("/v1/tasks", json=payload, headers=auth)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["task_id"]

    @staticmethod
    def events(response):
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    def test_service_evidence_worker_configuration(self):
        data = self.path / "fixture.sqlite"
        data.touch()
        argv = ["service", "--store", str(self.store.path), "--root", str(self.path),
                "--db", str(data), "--corpus", str(data)]
        for setting, flags, expected in (
            ("0", [], False), ("1", [], True), ("0", ["--separate-evidence-worker"], True),
            ("1", ["--no-separate-evidence-worker"], False),
        ):
            with self.subTest(setting=setting, flags=flags), patch("sys.argv", argv + flags), \
                 patch.dict("os.environ", {"PROFILER_SEPARATE_EVIDENCE_WORKER": setting}), \
                 patch("agent.service.create_app") as create, patch("agent.service.uvicorn.run"):
                main()
                self.assertEqual(create.call_args.kwargs["run_evidence_task"] is not None, expected)
        with patch("sys.argv", argv), patch.dict("os.environ", {"PROFILER_SEPARATE_EVIDENCE_WORKER": "true"}), \
             redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as stopped:
            main()
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("PROFILER_SEPARATE_EVIDENCE_WORKER must be 0 or 1", err.getvalue())

    def test_queue_policy_configuration_and_flag_precedence(self):
        data = self.path / "fixture.sqlite"
        data.touch()
        argv = ["service", "--store", str(self.store.path), "--root", str(self.path),
                "--db", str(data), "--corpus", str(data)]
        for flags, expected in (([], "session-round-robin"), (["--queue-policy", "fifo"], "fifo")):
            with patch("sys.argv", argv + flags), patch.dict("os.environ", {"PROFILER_QUEUE_POLICY": "session-round-robin"}), \
                 patch("agent.service.create_app") as create, patch("agent.service.uvicorn.run"):
                main()
                self.assertEqual(create.call_args.kwargs["queue_policy"], expected)
        with patch("sys.argv", argv), patch.dict("os.environ", {"PROFILER_QUEUE_POLICY": "other"}), \
             redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as stopped:
            main()
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("PROFILER_QUEUE_POLICY must be fifo or session-round-robin", err.getvalue())

    def test_shared_rate_limit_across_http_and_mcp(self):
        with self.client(rate=2) as client:
            first, other = self.auth(client), self.auth(client)
            self.assertEqual(client.get("/v1/tasks/absent", headers=first).status_code, 404)
            self.assertNotEqual(client.get("/mcp/", headers=first).status_code, 429)
            limited = client.get("/v1/tasks/absent", headers=first)
            self.assertEqual(limited.status_code, 429)
            self.assertGreater(int(limited.headers["Retry-After"]), 0)
            self.assertEqual(client.get("/v1/tasks/absent", headers=other).status_code, 404)

    def test_concurrent_requests_charge_a_verified_session_after_authentication(self):
        with self.client(rate=4) as client, ThreadPoolExecutor(max_workers=4) as readers:
            owner = self.auth(client)
            self.assertEqual(client.get("/v1/tasks/absent", headers=owner).status_code, 404)
            gate = threading.Barrier(4, timeout=5)
            authenticate = self.store.authenticate

            def verify_together(bearer):
                gate.wait()
                return authenticate(bearer)

            def read(_):
                return client.get("/v1/tasks/absent", headers=owner)

            with patch.object(self.store, "authenticate", side_effect=verify_together):
                replies = list(readers.map(read, range(4)))
            self.assertEqual(sorted(reply.status_code for reply in replies), [404, 404, 404, 429])
            rejected = next(reply for reply in replies if reply.status_code == 429)
            self.assertEqual(rejected.json()["error"]["code"], "rate_limited")

    def test_known_credential_cannot_authorize_a_later_request_without_the_store(self):
        with self.client(rate=4) as client:
            owner = self.auth(client)
            self.assertEqual(client.get("/v1/tasks/absent", headers=owner).status_code, 404)
            with patch.object(self.store, "authenticate", side_effect=TaskError("unauthorized", "Session absent")):
                reply = client.get("/v1/tasks/absent", headers=owner)
            self.assertEqual(reply.status_code, 401)

    def test_sse_observes_local_commits_and_falls_back_for_another_store(self):
        for external, interval in ((False, 5), (True, .1)):
            with self.subTest(external=external), patch("agent.service.EVENT_FALLBACK_SECONDS", interval), \
                 self.client(stream_seconds=3) as client, ThreadPoolExecutor(max_workers=1) as readers:
                auth = self.auth(client)
                task = self.new_task(client, auth, f"sse-commit-{external}")
                path = f"/v1/tasks/{task}"
                initial = threading.Event()
                event_page = self.store.event_page

                def observed(*args):
                    result = event_page(*args)
                    initial.set()
                    return result

                with patch.object(self.store, "event_page", side_effect=observed):
                    response = readers.submit(client.get, path + "/events", headers=auth)
                    self.assertTrue(initial.wait(2))
                    if external:
                        TaskStore(self.store.path).cancel(auth["Authorization"].split()[1], task)
                    else:
                        client.post(path + "/cancel", headers=auth).raise_for_status()
                    events = self.events(response.result(timeout=2).raise_for_status())
                self.assertEqual([event["kind"] for event in events], ["created", "cancel_requested", "cancelled"])
                resumed = self.events(client.get(path + "/events", headers=auth | {"Last-Event-ID": str(events[0]["id"])}))
                self.assertEqual(resumed, events[1:])

    def test_session_queue_limit_uses_configured_error_and_flag_precedence(self):
        data = self.path / "fixture.sqlite"
        data.touch()
        argv = ["service", "--store", str(self.store.path), "--root", str(self.path),
                "--db", str(data), "--corpus", str(data)]
        for flags, expected in (([], 8), (["--session-queue-limit", "0"], 0)):
            with patch("sys.argv", argv + flags), patch.dict("os.environ", {"PROFILER_SESSION_QUEUE_LIMIT": "8"}), \
                 patch("agent.service.create_app") as create, patch("agent.service.uvicorn.run"):
                main()
                self.assertEqual(create.call_args.kwargs["session_queue_limit"], expected)
        with patch("sys.argv", argv + ["--session-queue-limit", "17"]), redirect_stderr(StringIO()), \
             self.assertRaises(SystemExit) as stopped:
            main()
        self.assertEqual(stopped.exception.code, 2)

        started, release = threading.Event(), threading.Event()

        def worker(owner, task):
            started.set()
            if not release.wait(5):
                raise RuntimeError("The active task was not released")
            return self.store.cancel(owner, task)

        with TestClient(create_app(self.store, None, worker, session_queue_limit=1),
                        base_url="http://127.0.0.1:8765") as client:
            owner, other = self.auth(client), self.auth(client)
            paths = [f"/v1/tasks/{self.new_task(client, auth, name)}/resume"
                     for auth, name in ((owner, "active"), (owner, "surplus"), (other, "second"))]
            try:
                client.post(paths[0], headers=owner).raise_for_status()
                self.assertTrue(started.wait(2))
                surplus = client.post(paths[1], headers=owner)
                self.assertEqual((surplus.status_code, surplus.json()["error"]["code"], surplus.headers["Retry-After"]),
                                 (429, "session_queue_full", "1"))
                self.assertTrue(client.post(paths[2], headers=other).raise_for_status().json()["scheduled"])
            finally:
                release.set()

    def test_session_stream_limit_parses_environment_flag_and_bounds(self):
        data = self.path / "fixture.sqlite"
        data.touch()
        argv = ["service", "--store", str(self.store.path), "--root", str(self.path),
                "--db", str(data), "--corpus", str(data)]
        for setting, flags, expected in (("0", [], 0), ("4", [], 4), ("4", ["--session-stream-limit", "16"], 16)):
            with self.subTest(setting=setting, flags=flags), patch("sys.argv", argv + flags), \
                 patch.dict("os.environ", {"PROFILER_SESSION_STREAM_LIMIT": setting}), \
                 patch("agent.service.create_app") as create, patch("agent.service.uvicorn.run"):
                main()
                self.assertEqual(create.call_args.kwargs["session_stream_limit"], expected)
        for invalid in ("-1", "17", "bad"):
            with self.subTest(invalid=invalid), patch("sys.argv", argv + ["--session-stream-limit", invalid]), \
                 redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stopped:
                main()
            self.assertEqual(stopped.exception.code, 2)

    def test_fifo_is_bounded_idempotent_and_skips_cancelled_tasks(self):
        started = threading.Event()
        unblock = threading.Event()
        execution = []

        def worker(owner, task_id):
            execution.append(task_id)
            if len(execution) == 1:
                started.set()
                if not unblock.wait(5):
                    raise RuntimeError("Test did not release the running task")
            return self.store.cancel(owner, task_id)

        with patch("agent.service.QUEUE_LIMIT", 2), self.client(worker=worker) as client:
            a, b = self.auth(client), self.auth(client)
            active, skipped, first, last = [self.new_task(client, auth, f"fifo-{i}")
                                            for i, auth in enumerate((a, b, a, b))]
            def post(task, auth, queued=True):
                params = {} if queued else {"queued": "false"}
                return client.post(f"/v1/tasks/{task}/resume", params=params, headers=auth)

            self.assertEqual(post(active, a, queued=False).status_code, 202)
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(post(skipped, a).status_code, 404)
                self.assertTrue(post(skipped, b).json()["scheduled"])
                self.assertTrue(post(first, a).json()["scheduled"])
                self.assertTrue(post(first, a).json()["scheduled"])
                full = post(last, b)
                self.assertEqual((full.status_code, full.json()["error"]["code"]), (503, "queue_full"))
                self.assertEqual(full.headers["Retry-After"], "1")
                self.assertEqual(post(last, b, queued=False).json()["error"]["code"], "worker_busy")
                client.post(f"/v1/tasks/{skipped}/cancel", headers=b).raise_for_status()
                self.assertTrue(post(last, b).json()["scheduled"])
            finally:
                unblock.set()
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                if client.get(f"/v1/tasks/{last}", headers=b).json()["status"] == "cancelled":
                    break
                time.sleep(.02)
            self.assertEqual(execution, [active, first, last])
            first_events = self.events(client.get(f"/v1/tasks/{first}/events", headers=a))
            self.assertEqual(sum(event["kind"] == "dispatch_requested" for event in first_events), 1)
            self.assertIsNone(self.store.pending_dispatch())

    def test_queue_wait_limit_expires_with_the_model_lane_occupied(self):
        started, release = threading.Event(), threading.Event()
        clock = [100.0]
        self.store.clock = lambda: clock[0]
        calls = []

        def worker(owner, task_id):
            calls.append(task_id)
            if len(calls) == 1:
                started.set()
                if not release.wait(5):
                    raise RuntimeError("The running task was not released")
            return self.store.cancel(owner, task_id)

        with patch("agent.service.QUEUE_LIMIT", 2), self.client(worker=worker, stream_seconds=1) as client:
            owner, foreign = self.auth(client), self.auth(client)
            active, short, next_task = [f"/v1/tasks/{self.new_task(client, owner, key)}"
                                        for key in ("active", "short", "next")]
            try:
                client.post(active + "/resume", headers=owner).raise_for_status()
                self.assertTrue(started.wait(2))
                for params in ({"queue_wait_seconds": "nan"}, {"queue_wait_seconds": .01},
                               {"queued": "false", "queue_wait_seconds": 1}):
                    self.assertEqual(client.post(short + "/resume", headers=owner, params=params).status_code, 422)
                post = client.post(short + "/resume", headers=owner, params={"queue_wait_seconds": .25})
                self.assertTrue(post.raise_for_status().json()["scheduled"])
                self.assertEqual(client.post(next_task + "/resume", headers=owner).status_code, 503)
                clock[0] = 100.25
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    status = client.get(short, headers=owner).raise_for_status().json()
                    if status["status"] == "failed":
                        break
                    time.sleep(.03)
                self.assertEqual(status["result"]["stop_reason"], "queue_wait_timeout")
                events = self.events(client.get(short + "/events", headers=owner))
                self.assertEqual([item["kind"] for item in events], ["created", "dispatch_requested", "queue_wait_timeout"])
                self.assertEqual(client.get(short, headers=foreign).status_code, 404)
                self.assertFalse(client.post(short + "/resume", headers=owner).json()["scheduled"])
                self.assertTrue(client.post(next_task + "/resume", headers=owner).json()["scheduled"])
                self.assertEqual(calls, [active.rsplit("/", 1)[-1]])
                client.post(next_task + "/cancel", headers=owner).raise_for_status()
            finally:
                release.set()

    def test_separate_evidence_worker_bypasses_busy_slot_but_model_tasks_wait_in_order(self):
        started, unblocked, evidence_finished = threading.Event(), threading.Event(), threading.Event()
        second_finished = threading.Event()
        calls, evidence_calls = [], []

        def worker(owner, task_id):
            calls.append(task_id)
            started.set()
            if not unblocked.wait(5):
                raise RuntimeError("Test did not release the main slot")
            result = self.store.cancel(owner, task_id)
            if len(calls) == 2:
                second_finished.set()
            return result

        def evidence_worker(owner, task_id):
            evidence_calls.append(task_id)
            result = self.store.cancel(owner, task_id)
            evidence_finished.set()
            return result

        with self.client(worker=worker, evidence_worker=evidence_worker) as client:
            owner = self.auth(client)
            active, queued = (self.new_task(client, owner, name) for name in ("active", "queued"))
            spec = {"question": f"For trace {RUN}, report the measured SM occupancy."}
            evidence = client.post("/v1/tasks", headers=owner, json={"request_id": "evidence", "spec": spec})
            evidence_id = evidence.raise_for_status().json()["task_id"]
            try:
                client.post(f"/v1/tasks/{active}/resume", headers=owner).raise_for_status()
                self.assertTrue(started.wait(2))
                client.post(f"/v1/tasks/{queued}/resume", headers=owner).raise_for_status()
                client.post(f"/v1/tasks/{evidence_id}/resume", headers=owner).raise_for_status()
                self.assertTrue(evidence_finished.wait(2))
                self.assertEqual(calls, [active])
                self.assertEqual(evidence_calls, [evidence_id])
                self.assertEqual(client.get(f"/v1/tasks/{queued}", headers=owner).json()["status"], "queued")
            finally:
                unblocked.set()
            self.assertTrue(second_finished.wait(2))
        self.assertEqual(calls, [active, queued])

    def test_fifo_recovers_after_transient_queue_read_contention(self):
        token = self.store.new_session()
        task = self.store.create(token, TaskSpec(question="Dispatch recovery"), "read")["task_id"]
        self.store.enqueue(token, task, 16)
        dispatched = threading.Event()
        read_attempts = []
        original = self.store.pending_dispatch

        def briefly_busy():
            read_attempts.append(True)
            if len(read_attempts) == 1:
                raise TaskError("store_busy", "Injected read lock")
            return original()

        def worker(owner, task_id):
            result = self.store.cancel(owner, task_id)
            dispatched.set()
            return result

        with patch.object(self.store, "pending_dispatch", side_effect=briefly_busy), self.client(worker=worker):
            self.assertTrue(dispatched.wait(2))
        self.assertGreaterEqual(len(read_attempts), 2)
        self.assertEqual(self.store.status(token, task)["status"], "cancelled")

    def test_fifo_recovers_oldest_lease_after_restart(self):
        self.store = TaskStore(self.store.path, lease_seconds=5, clock=lambda: 10)
        token = self.store.new_session()
        first, second = [self.store.create(token, TaskSpec(question="Restart probe"), str(i))["task_id"]
                         for i in range(2)]
        self.store.enqueue(token, first, 16)
        self.store.enqueue(token, second, 16)
        self.store.acquire(token, first, "fixture")
        now = [11]
        self.store = TaskStore(self.store.path, clock=lambda: now[0])
        execution = []
        finish = threading.Event()

        def worker(owner, task_id):
            self.store.acquire(owner, task_id, "fixture")
            execution.append(task_id)
            # Cancel after the simulated lease holder has stopped, preserving the actual backing rows.
            now[0] += self.store.lease_seconds + 1
            result = self.store.cancel(owner, task_id)
            if task_id == second:
                finish.set()
            return result

        with self.client(worker=worker) as client:
            headers = {"Authorization": "Bearer " + token}
            self.assertFalse(finish.wait(.1))
            self.assertEqual(client.get(f"/v1/tasks/{second}", headers=headers).json()["status"], "queued")
            now[0] = 16
            self.assertTrue(finish.wait(2))
            self.assertEqual(execution, [first, second])
            self.assertIsNone(self.store.pending_dispatch())

    def test_inflight_heartbeat_renews_lease_beyond_its_original_expiry(self):
        now = [10]
        self.store = TaskStore(self.store.path, lease_seconds=6, heartbeat_seconds=.01, clock=lambda: now[0])
        token = self.store.new_session()
        task_id = self.store.create(token, TaskSpec(question="Heartbeat probe"), "heartbeat")["task_id"]
        self.store.enqueue(token, task_id, 16)
        lease = self.store.acquire(token, task_id, "fixture")
        renewed = threading.Event()
        renew = self.store.renew

        def observe(lease):
            renew(lease)
            renewed.set()

        now[0] = 14
        with patch.object(self.store, "renew", side_effect=observe), self.store.keep_lease(lease):
            self.assertTrue(renewed.wait(2))
            now[0] = 17
            contender = TaskStore(self.store.path, clock=lambda: now[0])
            with self.assertRaises(TaskError) as exc:
                contender.acquire(token, task_id, "fixture")
            self.assertEqual(exc.exception.code, "already_running")
        now[0] = self.store.pending_dispatch()[2] + 1
        replacement = contender.acquire(token, task_id, "fixture")
        self.assertNotEqual(lease.key, replacement.key)
        with self.assertRaises(TaskError) as exc:
            self.store.renew(lease)
        self.assertEqual(exc.exception.code, "lease_lost")
        self.assertEqual(self.store.pending_dispatch()[1], task_id)
        for error in ("already_running", "lease_lost", "worker_failed"):
            self.store.worker_error(token, task_id, error)
            self.assertEqual(self.store.pending_dispatch()[1], task_id)
        self.assertFalse(any(row["kind"] == "worker_error" for row in self.store.inspect(token, task_id)["events"]))

    def test_busy_task_registration_can_retry_same_request(self):
        payload = {"request_id": "busy-retry", "spec": {"question": "Explain CUDA Graphs"}}
        with self.client() as client:
            auth = self.auth(client)
            with closing(sqlite3.connect(self.store.path)) as competing:
                competing.execute("BEGIN IMMEDIATE")
                with patch("agent.task_store.BUSY_WAIT_SECONDS", .025):
                    blocked = client.post("/v1/tasks", json=payload, headers=auth)
                self.assertEqual(blocked.status_code, 503)
                self.assertEqual(blocked.json()["error"]["code"], "store_busy")
                self.assertEqual(blocked.headers["Retry-After"], "1")

            task_id = self.new_task(client, auth, "unrelated")
            admitted = client.post("/v1/tasks", json=payload, headers=auth)
            repeated = client.post("/v1/tasks", json=payload, headers=auth)
            self.assertEqual(admitted.status_code, 201)
            self.assertEqual(repeated.status_code, 201)
            saved = admitted.json()["task_id"]
            self.assertNotEqual(saved, task_id)
            self.assertEqual(repeated.json()["task_id"], saved)
            events = self.events(client.get(f"/v1/tasks/{saved}/events", headers=auth))
            self.assertEqual([event["kind"] for event in events], ["created", "duplicate_request"])

    def test_session_creation_is_rate_limited(self):
        with self.client() as client:
            for _ in range(12):
                self.auth(client)
            self.assertEqual(client.post("/v1/sessions").status_code, 429)

    def test_root_recheck_even_for_a_registered_id(self):
        outside_path = self.path / "outside.json"
        sentinel = b'{"secret":"SENTINEL-OUTSIDE-ROOT"}'
        outside_path.write_bytes(sentinel)
        root = self.path / "root"
        root.mkdir()
        indexed = self.path / "indexed.sqlite"
        ref = {"id": "registered", "file": "../outside.json", "sha256": sha256(sentinel).hexdigest(),
               "bytes": len(sentinel), "url": "https://example.com/registered"}
        with closing(sqlite3.connect(indexed)) as db, db:
            db.execute("CREATE TABLE artifacts(id TEXT PRIMARY KEY, payload TEXT)")
            db.execute("INSERT INTO artifacts VALUES (?,?)", (ref["id"], json.dumps(ref)))
        transport = ToolTransport(root, indexed, indexed)
        for reuse in (False, True):
            with self.subTest(reuse=reuse), self.client(transport=transport, reuse=reuse) as client:
                auth = self.auth(client)
                response = client.get("/v1/evidence", params={"evidence_id": ref["id"]}, headers=auth)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "path_outside_root")
                self.assertNotIn("SENTINEL-OUTSIDE-ROOT", response.text)

    def test_auth_and_body_limit_before_tool_execution(self):
        with self.client() as client:
            auth = self.auth(client)
            path = "/v1/tools/search_docs"
            self.assertEqual(client.post(path, json={}).status_code, 401)
            self.assertEqual(client.post(path, content=b"0" * (MAX_BODY + 1), headers=auth).status_code, 413)
            response = client.post(path, json={"query": "graph", "path": "../outside"}, headers=auth)
            self.assertEqual(response.json()["error"]["code"], "invalid_arguments")
            self.assertEqual(client.post(path, json={"query": "graph", "limit": "1"}, headers=auth).status_code, 422)

    def test_worker_retries_contention_once_for_queued_task(self):
        for recovers in (True, False):
            with self.subTest(recovers=recovers):
                attempts = []

                def run_when_ready(token, task_id):
                    attempts.append(task_id)
                    if len(attempts) == 1 or not recovers:
                        raise TaskError("store_busy", "Writer unavailable")
                    return self.store.cancel(token, task_id)

                with self.client(worker=run_when_ready) as client:
                    auth = self.auth(client)
                    task_id = self.new_task(client, auth)
                    url = f"/v1/tasks/{task_id}"
                    self.assertEqual(client.post(url + "/resume", headers=auth).status_code, 202)
                    deadline = time.monotonic() + 2
                    terminal_event = "cancelled" if recovers else "worker_error"
                    while time.monotonic() < deadline:
                        rows = self.events(client.get(url + "/events", headers=auth))
                        if rows[-1]["kind"] == terminal_event:
                            break
                    self.assertEqual(rows[-1]["kind"], terminal_event)
                    self.assertEqual(attempts, [task_id, task_id])
                    self.assertEqual(client.get(url, headers=auth).json()["status"],
                                     "cancelled" if recovers else "queued")
                    if not recovers:
                        self.assertEqual(rows[-1]["detail"], {"code": "store_busy"})

    def test_failed_setup_emits_a_resumable_error(self):
        received = threading.Event()

        def offline(token, task_id):
            received.set()
            raise ModelFailure("model_unavailable", "This text belongs only on the operator side")

        with self.client(worker=offline) as client:
            auth = self.auth(client)
            task_id = self.new_task(client, auth)
            url = f"/v1/tasks/{task_id}"
            self.assertEqual(client.post(url + "/resume", headers=auth).status_code, 202)
            self.assertTrue(received.wait(2))
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                response = client.get(url + "/events", headers=auth)
                errors = [e["detail"] for e in self.events(response) if e["kind"] == "worker_error"]
                if errors:
                    break
            self.assertEqual(errors, [{"code": "model_unavailable"}])
            self.assertNotIn("operator side", response.text)
            self.assertEqual(client.get(url, headers=auth).json()["status"], "queued")
            client.post(url + "/cancel", headers=auth).raise_for_status()
            after_error = {**auth, "Last-Event-ID": str(self.events(response)[-1]["id"])}
            self.assertEqual([e["kind"] for e in self.events(client.get(url + "/events", headers=after_error))],
                             ["cancel_requested", "cancelled"])

    def test_background_worker_is_bounded_without_losing_tasks(self):
        active, release = threading.Event(), threading.Event()

        def block(token, task_id):
            active.set()
            release.wait(3)

        with self.client(worker=block) as client:
            try:
                auth = self.auth(client)
                first = "/v1/tasks/" + self.new_task(client, auth, "first")
                second = "/v1/tasks/" + self.new_task(client, auth, "second")
                self.assertTrue(client.post(first + "/resume", params={"queued": "false"}, headers=auth).json()["scheduled"])
                self.assertTrue(active.wait(2))
                self.assertTrue(client.post(first + "/resume", params={"queued": "false"}, headers=auth).json()["scheduled"])
                self.assertEqual(client.post(second + "/resume", params={"queued": "false"}, headers=auth).status_code, 503)
                self.assertEqual(client.get(second, headers=auth).json()["status"], "queued")
            finally:
                release.set()

    def test_unexpected_worker_exception_releases_only_its_lease(self):
        token = self.store.new_session()
        task_id = self.store.create(token, TaskSpec(question="Find evidence"), "retry")["task_id"]
        with patch("agent.task_store.run", side_effect=RuntimeError("interrupted after acquiring a lease")):
            with self.assertRaises(RuntimeError):
                execute(self.store, token, task_id, None, None, lambda: "snapshot")
        self.assertEqual(self.store.status(token, task_id)["status"], "queued")
        self.assertEqual(self.store.acquire(token, task_id, "snapshot").task_id, task_id)

    def test_otel_traces_worker_candidates_and_never_exports_request_values(self):
        for reuse in (False, True):
            with self.subTest(reuse=reuse):
                self.check_tool_telemetry(reuse)

    def check_tool_telemetry(self, reuse):
        index = self.path / "docs.sqlite"
        url = "https://docs.pytorch.org/docs/2.7/notes/cuda.html"
        fixture = self.path / (digest(url.encode()) + ".html")
        fixture.write_text('<article id="pytorch-article"><h2>CUDA Graph</h2><p>CUDA Graph secret content</p></article>',
                           encoding="utf-8")
        update(index, self.path, self.path, [{"id": "cuda", "url": url, "title": "CUDA", "version": "2.7",
                                             "kind": "official_docs"}], offline=True)
        trace = self.path / f"agent-{reuse}.jsonl"
        transport = ToolTransport(self.path, index, index)
        with telemetry_file(trace), self.client(transport=transport, reuse=reuse) as client:
            auth = self.auth(client)
            body = {"query": "CUDA Graph private personal path", "limit": 1, "kind": "official_docs"}
            response = client.post("/v1/tools/search_docs", json={**body, "version": "2.7"}, headers=auth)
            response.raise_for_status()
            missing = client.post("/v1/tools/search_docs", json={**body, "version": "99.1"}, headers=auth)
            self.assertEqual(missing.json()["error"]["code"], "source_version_missing")
            client.get("/v1/tasks/private-path-ID", headers=auth)
        text = trace.read_text(encoding="utf-8")
        for private in (auth["Authorization"], "private personal path", "secret content", "private-path-ID"):
            self.assertNotIn(private, text)
        rows = [json.loads(line) for line in text.splitlines()]
        spans = {span["span_id"]: span for span in rows}
        bm25 = next(span for span in rows if span["name"] == "retrieval.bm25")
        self.assertEqual(spans[bm25["parent_id"]]["name"], "tool.invoke")
        self.assertEqual(bm25["attributes"]["candidate_count"], 1)
        self.assertEqual(len(bm25["attributes"]["candidate_sha256"][0]), 64)
        missing = next(span for span in rows if span["attributes"].get("error") == "source_version_missing")
        self.assertEqual(missing["status"], "ERROR")
