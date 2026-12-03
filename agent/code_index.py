"""Index bounded code excerpts from Git blobs without importing their contents."""

import ast
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from .evidence import EvidenceCatalog, EvidenceError, GITHUB, LAPTOP_PROTOCOL, NATIVE_PROTOCOLS, RunRequest
from .native_baseline import BASELINES, LAPTOP_SCRIPTS
from .ranking import bm25

FILES = ("scripts/round2_probe.py", "scripts/timing_protocol.py", "scripts/run_round2.py",
         "scripts/round2_analysis.py", "scripts/summarize.py", "scripts/profile_utils.py",
         "scripts/analyze_ffn_trace.py")
NATIVE_FILE = "scripts/benchmark.py"
NATIVE_COMMITS = {value[1] for value in BASELINES.values()} | LAPTOP_SCRIPTS.keys()


class CodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    query: str = Field(min_length=1, max_length=500)
    file: str | None = None
    symbol: str | None = None
    limit: int = Field(default=5, ge=1, le=12)


def python_chunks(text):
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text)
    parts = []

    def visit(body, parent=""):
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            symbol = f"{parent}.{node.name}" if parent else node.name
            parts.append((symbol, node.lineno, node.end_lineno))
            visit(node.body, symbol)

    visit(tree.body)
    for symbol, start, end in parts:
        for lo in range(start, end + 1, 26):
            hi = min(lo + 32 - 1, end)
            yield symbol, lo, hi, "".join(lines[lo - 1:hi])
            if hi == end:
                break


def build_code_index(db_path: Path, git_root: Path, catalog: EvidenceCatalog):
    commits = sorted({catalog.get_run_config(RunRequest(run_id=run["id"]))["config"]["source_commit"]
                      for run in catalog.list_runs()})
    total = 0
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS code_chunks(id TEXT PRIMARY KEY, source_commit TEXT, payload TEXT)")
        for commit in commits:
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise EvidenceError("invalid_version", "Expected a full source commit")
            registered_files = (NATIVE_FILE,) if commit in NATIVE_COMMITS else FILES
            available = set(subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", commit, "--", *registered_files], cwd=git_root,
                text=True, timeout=15).splitlines())
            for file in sorted(available.intersection(registered_files)):
                raw = subprocess.check_output(["git", "show", f"{commit}:{file}"], cwd=git_root, timeout=15)
                if commit in LAPTOP_SCRIPTS and LAPTOP_SCRIPTS[commit] not in {
                    hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest(),
                }:
                    raise EvidenceError("integrity_error", "Laptop benchmark source differs from its recorded script")
                for symbol, lo, hi, body in python_chunks(raw.decode("utf-8")):
                    key = f"{commit}:{file}:{symbol}:{lo}"
                    block = {"id": key, "commit": commit, "file": file, "symbol": symbol,
                             "line_start": lo, "line_end": hi,
                             "content_sha256": hashlib.sha256(body.encode()).hexdigest(), "context": body,
                             "url": f"{GITHUB}/{commit}/{quote(file)}#L{lo}-L{hi}"}
                    db.execute("INSERT OR REPLACE INTO code_chunks VALUES (?,?,?)",
                               (key, commit, json.dumps(block)))
                    total += 1
    return {"commits": commits, "chunks": total}


def search_code(db_path: Path, catalog: EvidenceCatalog, request: CodeRequest):
    record = catalog.get_run_config(RunRequest(run_id=request.run_id))
    config = record["config"]
    commit = config["source_commit"]
    if record["run"]["protocol"] in {LAPTOP_PROTOCOL, *NATIVE_PROTOCOLS.values()} and config["source_dirty"]:
        raise EvidenceError("source_version_missing", "The recorded commit does not identify this modified worktree")
    registered_files = (NATIVE_FILE,) if commit in NATIVE_COMMITS else FILES
    if request.file and request.file not in registered_files:
        raise EvidenceError("source_not_allowed", "File is not registered for code retrieval")
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='code_chunks'").fetchone()
        rows = db.execute("SELECT payload FROM code_chunks WHERE source_commit=?", (commit,)).fetchall() if table else []
    if not rows:
        return {"status": "source_version_missing", "commit": commit, "hits": []}
    candidates = {}
    for row in rows:
        source = json.loads(row[0])
        if request.file and request.file != source["file"]:
            continue
        if request.symbol and request.symbol not in (source["symbol"], source["symbol"].rsplit(".", 1)[-1]):
            continue
        if hashlib.sha256(source["context"].encode()).hexdigest() != source["content_sha256"]:
            raise EvidenceError("integrity_error", "Source excerpt hash differs from its index record")
        candidates[source["id"]] = source
    ranking = bm25(request.query, {key: source["context"] for key, source in candidates.items()})
    hits = [{**candidates[key], "score": score} for key, score in ranking[:request.limit]]
    return {"status": "ok" if hits else "no_match", "commit": commit, "hits": hits}
