"""Identify the same session and local task database across loopback endpoints."""

from hashlib import sha256
import re


TASK_STORE_ROUTE = "/v1/task-store"
TASK_STORE_HEADER = "x-profiler-task-store"
AFFINITY = re.compile(r"[0-9a-f]{64}")


def task_store_affinity(path, owner):
    info = path.stat()
    if not info.st_ino:
        raise OSError("Stable task-store file identity is unavailable")
    return sha256(f"{info.st_dev}:{info.st_ino}:{owner}".encode("ascii")).hexdigest()
