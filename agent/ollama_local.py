"""Ollama native chat/tool adapter for the Windows loopback service."""

import http.client
import json
import time

DEFAULT_MODEL = "qwen3:32b"
DEFAULT_DIGEST = "030ee887880fc378860c2dd35101da424377520441ae4bfe7be6deff8ade7840"


class ModelFailure(Exception):
    def __init__(self, code, message, *, retryable=False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class Ollama:
    def __init__(self, model=DEFAULT_MODEL, *, context=8192, output_tokens=640):
        self.model = model
        self.options = {"num_ctx": context, "num_predict": output_tokens, "seed": 2026, "temperature": 0}

    @staticmethod
    def request(path, payload=None, timeout=8):
        connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        try:
            connection.request("POST" if body is not None else "GET", path, body,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise ModelFailure("model_http_error", f"Ollama returned HTTP {response.status}",
                                   retryable=response.status in {502, 503, 504})
            raw = response.read(4_000_001)
            if len(raw) > 4_000_000:
                raise ModelFailure("model_response_invalid", "Ollama reply exceeds the response budget")
            return json.loads(raw)
        except TimeoutError as exc:
            # The server may still be unwinding the timed-out request.
            raise ModelFailure("model_timeout", "Ollama did not respond before the deadline") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise ModelFailure("model_unavailable", "Cannot reach the local Ollama service", retryable=True) from exc
        except (ValueError, UnicodeError) as exc:
            raise ModelFailure("model_response_invalid", "Ollama reply is not valid JSON") from exc
        finally:
            connection.close()

    def describe(self):
        version = self.request("/api/version")
        registry = self.request("/api/tags")
        entry = next((row for row in registry["models"] if row["name"] == self.model), None)
        if entry is None:
            raise ModelFailure("model_unavailable", "Configured Ollama model is absent from the local registry")
        if self.model == DEFAULT_MODEL and entry["digest"] != DEFAULT_DIGEST:
            raise ModelFailure("model_version_conflict", "The installed model digest differs from the P06 pin")
        info = self.request("/api/show", {"model": self.model})
        if "tools" not in info.get("capabilities", ()):
            raise ModelFailure("model_tools_unavailable", "Configured Ollama model does not advertise tools")
        return {"name": self.model, "digest": entry["digest"], "ollama_version": version["version"],
                "format": entry["details"]["format"], "quantization": entry["details"]["quantization_level"],
                "capabilities": info["capabilities"], "sampling": self.options, "think": False,
                "keep_alive": "60s"}

    def resident(self):
        return [r["name"] for r in self.request("/api/ps")["models"]]

    def release(self):
        return self.request("/api/generate", {"model": self.model, "keep_alive": 0})

    def release_and_confirm(self):
        started = time.monotonic()
        result = self.release().get("done_reason")
        deadline = time.monotonic() + 8
        names = []
        while True:
            timeout = max(.001, min(3, deadline - time.monotonic()))
            names = [row["name"] for row in self.request("/api/ps", timeout=timeout)["models"]]
            if self.model not in names or time.monotonic() >= deadline:
                break
            time.sleep(min(.25, max(0, deadline - time.monotonic())))
        return {"done_reason": result, "resident_after": names,
                "confirmed_unloaded": self.model not in names,
                "wall_seconds": time.monotonic() - started}

    def chat(self, messages, tools, timeout):
        started = time.perf_counter()
        reply = self.request("/api/chat",
                             {"model": self.model, "messages": messages, "tools": tools, "stream": False,
                              "think": False, "keep_alive": "60s", "options": self.options}, timeout=timeout)
        message = reply.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ModelFailure("model_response_invalid", "Expected an assistant response from Ollama")
        if not isinstance(message.get("content", ""), str) or not isinstance(message.get("tool_calls", []), list):
            raise ModelFailure("model_response_invalid", "Assistant content or tool calls have an invalid shape")
        event = {key: reply.get(key) for key in ("done_reason", "prompt_eval_count", "eval_count", "load_duration",
                                                  "total_duration", "prompt_eval_duration", "eval_duration")}
        event["wall_seconds"] = time.perf_counter() - started
        # Preserve model-generated content and native tool calls; the runner does not request reasoning.
        event["message"] = {key: message[key] for key in ("role", "content", "tool_calls") if key in message}
        return event
