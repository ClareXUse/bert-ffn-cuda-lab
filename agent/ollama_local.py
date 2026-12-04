"""Ollama native chat/tool adapter for the loopback service."""

import argparse
import http.client
import json
import os
import socket
import threading
import time

from .model_deadline import windows_exchange

DEFAULT_MODEL = "qwen3:32b"
DEFAULT_DIGEST = "030ee887880fc378860c2dd35101da424377520441ae4bfe7be6deff8ade7840"
DEFAULT_PORT = 11434


def add_model_port(parser):
    def port_number(raw):
        try:
            port = int(raw)
        except ValueError:
            port = 0
        if not 1 <= port <= 65535:
            raise argparse.ArgumentTypeError("Ollama loopback port must be an integer from 1 to 65535")
        return port

    parser.add_argument("--model-port", type=port_number,
                        default=os.environ.get("PROFILER_MODEL_PORT", str(DEFAULT_PORT)),
                        help="Ollama port on 127.0.0.1 (default 11434)")


class ModelFailure(Exception):
    def __init__(self, code, message, *, retryable=False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def object_response(value):
    if not isinstance(value, dict):
        raise ModelFailure("model_response_invalid", "Expected a JSON object from Ollama")
    return value


def shape(condition, message):
    if not condition:
        raise ModelFailure("model_response_invalid", message)


def reject_constant(value):
    raise ValueError("Non-finite JSON constant")


def model_names(reply):
    rows = object_response(reply).get("models")
    shape(isinstance(rows, list) and all(
        isinstance(r, dict) and isinstance(r.get("name"), str) for r in rows
    ), "Invalid Ollama model list")
    return rows


def remaining_time(deadline):
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise ModelFailure("model_timeout", "Ollama request time budget expired")
    return remaining


class Ollama:
    def __init__(self, model=DEFAULT_MODEL, *, context=8192, output_tokens=640, port=DEFAULT_PORT):
        self.model = model
        self.port = port
        self.options = {"num_ctx": context, "num_predict": output_tokens, "seed": 2026, "temperature": 0}

    def request(self, path, payload=None, timeout=8):
        deadline = time.perf_counter() + timeout
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        expired = threading.Event()
        sock = None

        def abort():
            # Interrupt send, headers and body even if bytes are trickling in.
            expired.set()
            connected = sock
            if connected is not None:
                try:
                    connected.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        def check_deadline():
            if expired.is_set() or time.perf_counter() >= deadline:
                raise TimeoutError

        def exchange(*, portable=False):
            nonlocal sock
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=remaining_time(deadline))
            watchdog = response = None
            try:
                check_deadline()
                # There is a single numeric loopback address, with no DNS or retries.
                connection.connect()
                # HTTP/1.0 can detach connection.sock while its file is still open.
                sock = connection.sock
                if portable:
                    watchdog = threading.Timer(max(0, deadline - time.perf_counter()), abort)
                    watchdog.daemon = True
                    watchdog.start()
                check_deadline()
                connection.request("POST" if body is not None else "GET", path, body,
                                   {"Content-Type": "application/json"})
                response = connection.getresponse()
                check_deadline()
                if response.status != 200:
                    raise ModelFailure("model_http_error", f"Ollama returned HTTP {response.status}",
                                       retryable=response.status in {502, 503, 504})
                raw = response.read(4_000_001)
                check_deadline()
                if len(raw) > 4_000_000:
                    raise ModelFailure("model_response_invalid", "Ollama reply exceeds the response budget")
                reply = object_response(json.loads(raw, parse_constant=reject_constant))
                check_deadline()
                return reply
            finally:
                if watchdog is not None:
                    watchdog.cancel()
                if response is not None:
                    response.close()
                connection.close()

        try:
            reply = windows_exchange(deadline, exchange, abort)
            return exchange(portable=True) if reply is None else reply
        except TimeoutError as exc:
            # The server may still be unwinding the timed-out request.
            raise ModelFailure("model_timeout", "Ollama did not respond before the deadline") from exc
        except (OSError, http.client.HTTPException) as exc:
            if expired.is_set() or time.perf_counter() >= deadline:
                raise ModelFailure("model_timeout", "Ollama did not respond before the deadline") from exc
            raise ModelFailure("model_unavailable", "Cannot reach the local Ollama service", retryable=True) from exc
        except (ValueError, UnicodeError) as exc:
            raise ModelFailure("model_response_invalid", "Ollama reply is not valid JSON") from exc

    def describe(self, timeout=8):
        deadline = time.perf_counter() + timeout

        def read(path, payload=None):
            return self.request(path, payload, timeout=remaining_time(deadline))

        version = object_response(read("/api/version")).get("version")
        shape(isinstance(version, str), "Invalid Ollama service version")
        entry = next((row for row in model_names(read("/api/tags")) if row["name"] == self.model), None)
        if entry is None:
            raise ModelFailure("model_not_installed", "Configured Ollama model is absent from the local registry")
        digest = entry.get("digest")
        details = entry.get("details")
        shape(isinstance(digest, str) and isinstance(details, dict) and
              all(isinstance(details.get(k), str) for k in ("format", "quantization_level")),
              "Invalid Ollama model metadata")
        if self.model == DEFAULT_MODEL and digest != DEFAULT_DIGEST:
            raise ModelFailure("model_version_conflict", "The installed model digest differs from the P06 pin")
        capabilities = object_response(read("/api/show", {"model": self.model})).get("capabilities")
        shape(isinstance(capabilities, list) and all(isinstance(item, str) for item in capabilities),
              "Invalid Ollama model capabilities")
        if "tools" not in capabilities:
            raise ModelFailure("model_tools_unavailable", "Configured Ollama model does not advertise tools")
        return {"name": self.model, "digest": digest, "ollama_version": version,
                "format": details["format"], "quantization": details["quantization_level"],
                "capabilities": capabilities, "sampling": self.options, "think": False,
                "keep_alive": "60s"}

    def resident(self, timeout=8):
        return [r["name"] for r in model_names(self.request("/api/ps", timeout=timeout))]

    def admit(self, timeout):
        deadline = time.perf_counter() + timeout
        if any(name != self.model for name in self.resident(timeout=remaining_time(deadline))):
            raise ModelFailure("model_busy", "Another local model is resident")
        return self.describe(timeout=remaining_time(deadline))

    def release(self):
        return self.request("/api/generate", {"model": self.model, "keep_alive": 0})

    def release_and_confirm(self):
        started = time.perf_counter()
        result = self.release().get("done_reason")
        deadline = time.perf_counter() + 8
        names = []
        while True:
            timeout = max(.001, min(3, deadline - time.perf_counter()))
            names = [row["name"] for row in model_names(self.request("/api/ps", timeout=timeout))]
            if self.model not in names or time.perf_counter() >= deadline:
                break
            time.sleep(min(.25, max(0, deadline - time.perf_counter())))
        return {"done_reason": result, "resident_after": names,
                "confirmed_unloaded": self.model not in names,
                "wall_seconds": time.perf_counter() - started}

    def chat(self, messages, tools, timeout, *, response_schema=None):
        started = time.perf_counter()
        payload = {"model": self.model, "messages": messages, "tools": tools, "stream": False,
                   "think": False, "keep_alive": "60s", "options": self.options}
        if response_schema is not None:
            payload["format"] = response_schema
        reply = self.request("/api/chat", payload, timeout=timeout)
        reply = object_response(reply)
        message = reply.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ModelFailure("model_response_invalid", "Expected an assistant response from Ollama")
        if not isinstance(message.get("content", ""), str) or not isinstance(message.get("tool_calls", []), list):
            raise ModelFailure("model_response_invalid", "Assistant content or tool calls have an invalid shape")
        for call in message.get("tool_calls", []):
            function = call.get("function") if isinstance(call, dict) else None
            shape(isinstance(function, dict) and isinstance(function.get("name"), str)
                  and isinstance(function.get("arguments"), dict), "Invalid Ollama tool envelope")
        event = {key: reply.get(key) for key in ("done_reason", "prompt_eval_count", "eval_count", "load_duration",
                                                  "total_duration", "prompt_eval_duration", "eval_duration")}
        shape(event["done_reason"] is None or isinstance(event["done_reason"], str), "Invalid Ollama stop reason")
        for key, value in event.items():
            if key != "done_reason":
                shape(value is None or (type(value) is int and value >= 0), "Invalid Ollama usage metric: " + key)
        event["wall_seconds"] = time.perf_counter() - started
        # Preserve model-generated content and native tool calls; the runner does not request reasoning.
        event["message"] = {key: message[key] for key in ("role", "content", "tool_calls") if key in message}
        return event
