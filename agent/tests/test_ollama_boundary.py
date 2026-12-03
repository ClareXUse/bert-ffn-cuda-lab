import argparse
from contextlib import redirect_stderr, redirect_stdout
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from agent.model_deadline import windows_exchange
from agent.ollama_local import DEFAULT_PORT, ModelFailure, Ollama, add_model_port
from agent.runtime import Budget, DECLARATION_ENVELOPE, main, run


class NoTools:
    def invoke(self, *args):
        raise AssertionError("A rejected model response must not invoke tools")


class OllamaBoundaryTests(unittest.TestCase):
    def test_model_port_uses_default_environment_or_flag_without_accepting_urls(self):
        for environment, options, port in (
            ({}, [], DEFAULT_PORT),
            ({"PROFILER_MODEL_PORT": "12345"}, [], 12345),
            ({"PROFILER_MODEL_PORT": "12345"}, ["--model-port", "54321"], 54321),
        ):
            with self.subTest(options=options, environment=environment), patch.dict("os.environ", environment, clear=True):
                parser = argparse.ArgumentParser()
                add_model_port(parser)
                self.assertEqual(parser.parse_args(options).model_port, port)
        for invalid in ("0", "65536", "http://127.0.0.1:11434", "localhost"):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["--model-port", invalid])

    def test_reachable_service_distinguishes_missing_model_from_connection_failure(self):
        with patch.object(Ollama, "request", side_effect=[{"version": "0.23.0"}, {"models": []}]) as request:
            with self.assertRaises(ModelFailure) as missing:
                Ollama().describe()
        self.assertEqual(missing.exception.code, "model_not_installed")
        self.assertEqual([item.args[0] for item in request.call_args_list], ["/api/version", "/api/tags"])

    def test_model_admission_shares_one_deadline_across_metadata_requests(self):
        clock, seen = [0.0], []

        def request(path, payload=None, timeout=8):
            seen.append((path, timeout))
            clock[0] += .03
            return {"/api/ps": {"models": []}, "/api/version": {"version": "0.23.0"}}[path]

        with patch("agent.ollama_local.time.perf_counter", side_effect=lambda: clock[0]), \
             patch.object(Ollama, "request", side_effect=request):
            with self.assertRaises(ModelFailure) as elapsed:
                Ollama().admit(.05)
        self.assertEqual(elapsed.exception.code, "model_timeout")
        self.assertEqual([path for path, _ in seen], ["/api/ps", "/api/version"])
        self.assertAlmostEqual(seen[0][1], .05)
        self.assertAlmostEqual(seen[1][1], .02)

    def test_schema_limits_the_envelope_and_unverified_claims_still_fail(self):
        malformed = {"role": "assistant", "content": '{"status":"answered","claims":[{"kind":"bogus"}]}'}
        with patch.object(Ollama, "request", return_value={"message": malformed}) as request:
            result = run("A fixed comparison", Ollama(), NoTools(), verify_claims=True,
                         workflow=(item for item in ()), constrain_declarations=True)
        self.assertEqual(result["stop_reason"], "invalid_final_response")
        self.assertEqual(request.call_count, 2)
        for call in request.call_args_list:
            self.assertEqual(call.args[1]["format"], DECLARATION_ENVELOPE)
            self.assertEqual(call.args[1]["tools"], [])
        with patch.object(Ollama, "request", return_value={"message": malformed}) as request:
            Ollama().chat([], [], 1)
        self.assertNotIn("format", request.call_args.args[1])

    def test_slow_interleaved_headers_and_body_obey_absolute_deadline(self):
        for phase in ("headers", "body"):
            with self.subTest(phase=phase):
                class Handler(BaseHTTPRequestHandler):
                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        payload = b'{"message":{"role":"assistant","content":"ok"}}'
                        try:
                            if phase == "headers":
                                self.wfile.write(b"HTTP/1.0 200 OK\r\n")
                                for _ in range(24):
                                    self.wfile.write(b"X-Slow: a\r\n")
                                    time.sleep(.018)
                            else:
                                self.wfile.write(b"HTTP/1.0 200 OK\r\n")
                            self.wfile.write(b"Content-Length: " + str(len(payload)).encode() + b"\r\n\r\n")
                            for byte in payload:
                                self.wfile.write(bytes((byte,)))
                                time.sleep(.018)
                        except OSError:
                            pass

                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
                worker.start()
                original = http.client.HTTPConnection
                try:
                    with patch("agent.ollama_local.http.client.HTTPConnection",
                               side_effect=lambda host, port, timeout: original(
                                   host, server.server_port, timeout=timeout)):
                        start = time.perf_counter()
                        result = run("Deadline regression", Ollama(), NoTools(),
                                     budget=Budget(total_seconds=.08, model_timeout=.08, model_retries=0))
                        elapsed = time.perf_counter() - start
                finally:
                    server.shutdown()
                    server.server_close()
                    worker.join()
                self.assertLess(elapsed, .20)
                self.assertIn(result["stop_reason"], ("time_budget_exhausted", "model_timeout"))
                self.assertEqual(result["trace"][-1]["code"], "model_timeout")

    def test_malformed_reply_cannot_escape_as_an_exception(self):
        for reply in ([], {"message": []}, {
            "message": {"role": "assistant"}, "eval_count": "unreliable"
        }, {"message": {"role": "assistant", "tool_calls": ["malformed"]}}):
            with self.subTest(reply=reply), patch.object(Ollama, "request", return_value=reply):
                result = run("Malformed payload", Ollama(), NoTools())
                self.assertEqual(result["stop_reason"], "model_response_invalid")
                self.assertEqual(result["trace"][-1]["code"], "model_response_invalid")
                self.assertEqual(result["tokens"], {"input": 0, "output": 0})

    @unittest.skipUnless(sys.platform == "win32", "Requires Windows waitable timers")
    def test_windows_timeout_returns_while_network_worker_is_still_exiting(self):
        entered, abort_requested, allow_exit, exited = (threading.Event() for _ in range(4))

        def exchange():
            entered.set()
            allow_exit.wait(2)
            exited.set()
            return {"late": True}

        try:
            try:
                native = windows_exchange(time.perf_counter() + .08, exchange, abort_requested.set)
            except TimeoutError:
                self.assertTrue(entered.is_set())
                self.assertTrue(abort_requested.is_set())
                self.assertFalse(exited.is_set())
            else:
                if native is None:
                    self.skipTest("High-resolution waitable timer unavailable")
                self.fail("An overdue transport completed inside the request budget")
        finally:
            allow_exit.set()
            if entered.is_set():
                self.assertTrue(exited.wait(1))

    def test_cli_saves_invalid_chat_response_as_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "fault.json"
            argv = ["runtime", "--root", directory, "--db", directory, "--corpus", directory,
                    "--out", str(dest), "--question", "Test invalid response"]
            with patch("sys.argv", argv), patch.object(Ollama, "describe", return_value={}), \
                 patch.object(Ollama, "resident", return_value=["qwen3:32b"]), \
                 patch.object(Ollama, "request", return_value=[]), redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 2)
            output = json.loads(dest.read_bytes())
            self.assertEqual(output["stop_reason"], "model_response_invalid")
            self.assertEqual(output["trace"][-1]["code"], "model_response_invalid")
