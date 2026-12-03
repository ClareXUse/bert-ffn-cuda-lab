"""Size-bounded JSONL files for one telemetry writer per base path."""

from contextlib import contextmanager
import logging
import os
import re
import time


def segment_paths(base):
    pattern = re.compile(re.escape(base.name) + r"\.segment-[0-9]{12}")
    return sorted(path for path in base.parent.iterdir()
                  if pattern.fullmatch(path.name) and not path.is_symlink() and path.is_file())


class SegmentedSpans:
    def __init__(self, base, max_bytes, retained):
        if max_bytes <= 0 or retained <= 0:
            raise ValueError("Segment size and retained segment count must be positive")
        self.base = base
        self.max_bytes = max_bytes
        self.retained = retained
        self.paths = segment_paths(base)
        self.sequence = int(self.paths[-1].name.rsplit("-", 1)[1]) if self.paths else 0
        self.output = None
        self.size = 0
        self.warn_after = 0.0

    @contextmanager
    def open(self, mode, *, encoding, newline):
        """Supply the append-only text sink used by the span exporter."""
        if (mode, encoding, newline) != ("a", "utf-8", "\n"):
            raise ValueError("Telemetry segments use UTF-8 append mode with LF newlines")
        with self:
            yield self

    def __enter__(self):
        self.prune(self.retained)
        if self.paths:
            candidate = self.paths[-1]
            with candidate.open("rb") as current:
                self.size = current.seek(0, os.SEEK_END)
                if self.size:
                    current.seek(-1, os.SEEK_END)
                complete = not self.size or current.read(1) == b"\n"
            if complete and self.size < self.max_bytes:
                self.output = candidate.open("ab", buffering=0)
        if self.output is None:
            self.roll()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.output is not None:
            self.output.close()
            self.output = None

    def prune(self, limit):
        while len(self.paths) > limit:
            self.paths[0].unlink(missing_ok=True)
            self.paths.pop(0)

    def roll(self):
        self.close()
        self.prune(self.retained - 1)
        path = self.base.with_name(f"{self.base.name}.segment-{self.sequence + 1:012d}")
        self.output = path.open("xb", buffering=0)
        self.sequence += 1
        self.paths.append(path)
        self.size = 0

    def append_record(self, raw):
        if len(raw) > self.max_bytes:
            raise ValueError("The span exceeds the configured segment size")
        if self.output is None or self.size + len(raw) > self.max_bytes:
            self.roll()
        try:
            if self.output.write(raw) != len(raw):
                raise OSError("Incomplete span write")
        except OSError:
            # Preserve the partial tail separately if recording can resume.
            self.close()
            raise
        self.size += len(raw)

    def write(self, text):
        try:
            self.append_record(text.encode("utf-8"))
        except (OSError, ValueError):
            now = time.monotonic()
            if now >= self.warn_after:
                logging.getLogger(__name__).warning("Telemetry write failed. Check disk access and the span size limit.")
                self.warn_after = now + 60
            return 0
        return len(text)

    def flush(self):
        if self.output is not None:
            self.output.flush()
