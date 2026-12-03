"""Recompute saved tool results against a registered evidence workspace."""

from .evaluation_snapshot import encode
from .evidence import EvidenceCatalog
from .runtime_tools import dispatch


REPLAYABLE_TOOL_ERRORS = {"no_runs", "no_match", "unknown_run", "config_conflict", "evidence_unavailable",
                          "unknown_evidence", "source_version_missing"}


class RegisteredReceiptReplay:
    def __init__(self, root, *, db=None, corpus=None):
        self.catalog = EvidenceCatalog(root, db if db is not None else root / "evidence.sqlite")
        self.corpus = corpus if corpus is not None else root / "corpus.sqlite"
        if not self.corpus.is_file():
            raise ValueError("The evidence root must include both registered SQLite indexes")

    def audit(self, tools):
        checked = skipped = 0
        for index, event in enumerate(tools, 1):
            recorded = event["result"]
            code = (recorded.get("error") or {}).get("code")
            if recorded["status"] != "ok" and code not in REPLAYABLE_TOOL_ERRORS:
                skipped += 1
                continue
            name = event["name"]
            expected = dispatch(self.catalog, self.corpus, name, event.get("effective_arguments", event["arguments"]))
            if encode(expected.model_dump(mode="json")) != encode(recorded):
                raise ValueError(f"Registered evidence differs at tool receipt {index} ({name})")
            checked += 1
        return {"matched_tool_receipts": checked, "skipped_non_catalog_failures": skipped}
