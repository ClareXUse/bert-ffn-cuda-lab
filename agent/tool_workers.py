"""Reusable subprocess slots for the service's read-only tools."""

import asyncio
import json
import subprocess

import anyio

from .runtime_tools import MAX_TOOL_REPLY, MAX_TOOL_REQUEST, TOOLS, WorkerReply, failure
from .telemetry import accept_worker_stages, active, phase, source_key


class ToolWorkers:
    def __init__(self, command, slots):
        self.command = tuple(command)
        self.processes = [None] * slots
        self.idle = list(range(slots))
        self.closed = False

    async def __aenter__(self):
        self.closed = False
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        await asyncio.gather(*(self.discard(slot) for slot in range(len(self.processes))))

    async def discard(self, slot):
        process = self.processes[slot]
        self.processes[slot] = None
        if process is not None:
            with anyio.CancelScope(shield=True):
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                # Drain any remaining pipe data before waiting for process exit.
                await process.communicate()

    async def exchange(self, slot, payload, metrics):
        process = self.processes[slot]
        if process is None or process.returncode is not None:
            await self.discard(slot)
            command = [*self.command, "--stream"]
            if active():
                command.append("--timing")
            process = await asyncio.create_subprocess_exec(
                *command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, limit=MAX_TOOL_REPLY,
            )
            self.processes[slot] = process
            metrics["worker_started"] = True
        else:
            metrics["worker_started"] = False
        process.stdin.write(payload)
        await process.stdin.drain()
        reply = await process.stdout.readline()
        if len(reply) > MAX_TOOL_REPLY or not reply.endswith(b"\n"):
            raise ValueError("Invalid tool worker frame")
        decoded = WorkerReply.model_validate_json(reply)
        if active() and decoded.stages:
            accept_worker_stages(json.dumps(decoded.stages, ensure_ascii=True))
        return decoded.result

    async def invoke(self, name, arguments, timeout):
        payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False).encode("utf-8") + b"\n"
        if len(payload) > MAX_TOOL_REQUEST:
            return failure("invalid_arguments", "Arguments exceed the tool worker request limit.")
        if self.closed or not self.idle:
            return failure("tool_busy", "All tool slots are busy; retry shortly")
        slot = self.idle.pop()
        try:
            with phase("tool.invoke", {"tool": name if name in TOOLS else "unknown_tool"}) as metrics:
                try:
                    result = await asyncio.wait_for(self.exchange(slot, payload, metrics), timeout)
                except asyncio.TimeoutError:
                    await self.discard(slot)
                    result = failure("tool_timeout", "Tool deadline exceeded; change the search or use another source.")
                except (OSError, ValueError):
                    await self.discard(slot)
                    result = failure("tool_failed", "Local tool output could not be read or validated.")
                except asyncio.CancelledError:
                    await self.discard(slot)
                    raise
                metrics["source_count"] = len(result.sources)
                if result.error:
                    metrics["error"] = result.error.code
                if active() and result.sources:
                    metrics["source_sha256"] = [source_key(source.source_id) for source in result.sources]
                return result
        finally:
            self.idle.append(slot)
