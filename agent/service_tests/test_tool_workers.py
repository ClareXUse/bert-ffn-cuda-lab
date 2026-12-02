import asyncio
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

from agent.runtime import ToolTransport
from agent.tool_workers import ToolWorkers

WORKER = """
import json, os, sys, time
for line in sys.stdin.buffer:
    args = json.loads(line)["arguments"]
    if args.get("delay"):
        time.sleep(15)
    if args.get("invalid"):
        print("[]", flush=True)
        continue
    if args.get("oversized"):
        print("x" * (128 * 1024), flush=True)
        continue
    result = {"status": "ok", "data": {"pid": os.getpid(), "echo": args}}
    print(json.dumps({"result": result}), flush=True)
"""


class ToolWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_worker_reuses_process_and_matches_single_use(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / "evidence.sqlite"
            with closing(sqlite3.connect(db)) as connection, connection:
                connection.execute("CREATE TABLE runs(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            transport = ToolTransport(root, db, root / "corpus.sqlite")
            async with ToolWorkers(transport.command, 1) as pool:
                expect = await asyncio.to_thread(transport.invoke, "list_runs", {}, 5)
                first = await pool.invoke("list_runs", {}, 5)
                process = pool.processes[0]
                second = await pool.invoke("list_runs", {"cohort": "absent"}, 5)
                self.assertEqual(first.model_dump_json(), expect.model_dump_json())
                self.assertEqual(second.error.code, "no_runs")
                self.assertIs(pool.processes[0], process)
            self.assertIsNotNone(process.returncode)

    async def test_timeout_and_invalid_reply_discard_process_without_reusing_frames(self):
        async with ToolWorkers([sys.executable, "-u", "-c", WORKER], 1) as pool:
            start = await pool.invoke("list_runs", {"value": "first"}, 5)
            self.assertEqual(start.data["echo"]["value"], "first")
            process = pool.processes[0]
            clock = time.monotonic()
            timed_out = await pool.invoke("list_runs", {"delay": True}, .08)
            self.assertEqual(timed_out.error.code, "tool_timeout")
            self.assertLess(time.monotonic() - clock, 1.5)
            self.assertIsNotNone(process.returncode)
            recovered = await pool.invoke("list_runs", {"value": "second"}, 5)
            self.assertEqual(recovered.data["echo"]["value"], "second")

            for broken in ("invalid", "oversized"):
                process = pool.processes[0]
                malformed = await pool.invoke("list_runs", {broken: True}, 5)
                self.assertEqual(malformed.error.code, "tool_failed")
                self.assertIsNotNone(process.returncode)
                last = await pool.invoke("list_runs", {"value": broken}, 5)
                self.assertEqual(last.data["echo"]["value"], broken)

    async def test_inflight_cancellation_reaps_process_and_releases_slot(self):
        async with ToolWorkers([sys.executable, "-u", "-c", WORKER], 1) as pool:
            await pool.invoke("list_runs", {}, 5)
            process = pool.processes[0]
            in_flight = asyncio.create_task(pool.invoke("list_runs", {"delay": True}, 5))
            await asyncio.sleep(0)
            busy = await pool.invoke("list_runs", {}, 5)
            self.assertEqual(busy.error.code, "tool_busy")
            in_flight.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await in_flight
            self.assertIsNotNone(process.returncode)
            recovered = await pool.invoke("list_runs", {"value": "after cancellation"}, 5)
            self.assertEqual(recovered.data["echo"]["value"], "after cancellation")
