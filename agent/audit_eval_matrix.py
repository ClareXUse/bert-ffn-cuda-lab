"""Check evaluation labels against raw timings, pinned Git, document content and live receipts."""

import argparse
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
import sqlite3
import subprocess

from pydantic import TypeAdapter

from .assemble_development import write_json
from .audit_eval_numbers import audit, audit_traces
from .claim_verification import official_facts
from .corpus import passages
from .eval_freeze import Label, read_bundle
from .evidence import EvidenceCatalog
from .runtime_tools import dispatch


def check_sources(catalog, corpus, repo, labels):
    docs = {item["id"]: item for item in passages(corpus, kind="official_docs")}
    pins = {item["id"]: item for fact in official_facts().values() for item in fact["proofs"]}
    ids = sorted({source for label in labels for source in label.source_ids})
    checked = {"experiment": [], "code": [], "official_docs": []}
    with closing(sqlite3.connect(catalog.db_path.as_uri() + "?mode=ro", uri=True)) as db:
        for source in ids:
            if source in docs:
                doc = docs[source]
                actual = sha256(doc["body"][:1200].encode()).hexdigest()
                pin = pins.get(source)
                if (pin is None or doc["url"] != pin["url"]
                    or doc["source"]["source_digest"] != pin["source_digest"] or actual != pin["excerpt_sha256"]):
                    raise ValueError(f"Document evidence identity differs for {source}")
                checked["official_docs"].append({"id": source, "excerpt_sha256": actual})
            elif source.count(":") == 3:
                row = db.execute("SELECT payload FROM code_chunks WHERE id=?", (source,)).fetchone()
                if row is None:
                    raise ValueError(f"Code evidence is absent for {source}")
                block = json.loads(row[0])
                raw = subprocess.check_output(
                    ["git", "show", f"{block['commit']}:{block['file']}"], cwd=repo, timeout=15)
                excerpt = "".join(raw.decode("utf-8").splitlines(keepends=True)
                                  [block["line_start"] - 1:block["line_end"]])
                actual = sha256(excerpt.encode()).hexdigest()
                if excerpt != block["context"] or actual != block["content_sha256"]:
                    raise ValueError(f"Pinned Git excerpt differs for {source}")
                checked["code"].append({"id": source, "excerpt_sha256": actual})
            else:
                ref, payload = catalog._read(source)
                checked["experiment"].append({"id": source, "sha256": ref.sha256, "bytes": len(payload)})
    return checked


def check_refusals(catalog, corpus, labels):
    receipts = []
    for label in labels:
        for target in label.refusal_receipts:
            names, values = zip(*target.arguments.items(), strict=True)
            if prod(map(len, values)) > 64:
                raise ValueError(f"Too many allowed receipt combinations for {label.id}")
            for values_for_call in product(*values):
                args = dict(zip(names, values_for_call, strict=True))
                if target.tool == "search_docs" and target.error == "source_version_missing":
                    # A missing exact version is independent of the query text.
                    args.setdefault("query", "profiler documentation")
                result = dispatch(catalog, corpus, target.tool, args)
                if target.error:
                    observed = result.error.code if result.error else None
                    expected = target.error
                else:
                    data = result.data if result.status == "ok" else {}
                    rows = data.get("runs", [])
                    observed = sorted({row["mode"] for row in rows}) if len(rows) == data.get("matches") else None
                    expected = sorted(set(target.modes))
                if observed != expected:
                    raise ValueError(f"Receipt label disagrees with the tool for {label.id}: {observed!r}")
                receipts.append({"case_id": label.id, "tool": target.tool, "arguments": args, "observed": observed})
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "db", "corpus", "repo", "questions", "labels", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    bundle, *_ = read_bundle(args.questions, args.labels, "development")
    labels = TypeAdapter(list[Label]).validate_json(args.labels.read_bytes())
    catalog = EvidenceCatalog(args.root, args.db)
    mismatches, timings = audit(catalog, labels)
    if mismatches:
        raise ValueError("Timing targets differ from raw CSVs")
    sources = check_sources(catalog, args.corpus, args.repo, labels)
    refusals = check_refusals(catalog, args.corpus, labels)
    report = {"bundle": bundle, "sources": sources, "timing_conditions": timings,
              "trace_targets": audit_traces(catalog, labels), "refusal_receipts": refusals}
    write_json(args.output, report)
    print(f"Checked {sum(map(len, sources.values()))} source IDs, {len(timings)} timing groups "
          f"and {len(refusals)} refusal arguments.")


if __name__ == "__main__":
    main()
