"""Verify live PostgreSQL indexing and ranking against the local vector fallback."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import uuid

from .corpus import passages
from .evidence import EvidenceError
from .pgvector_backend import PgVectorBackend, literal
from .retrieval import LocalModels, SQLiteVectors, represent, text_hash

MAX_ABS_SCORE_DELTA = 1e-5
SCOPES = (
    ("cuda-timing", "asynchronous CUDA execution elapsed time events", "2.7", "official_docs"),
    ("profiler-trace", "torch profiler export chrome trace JSON", "2.7", "official_docs"),
    ("replay", "CUDA Graph graph replay host launch overhead", "2.7", "official_docs"),
    ("review-cases", "legacy additional replay warmup sampling CSV", None, "review_case"),
    ("report", "monitoring GPU event P50 protocol", None, "experiment_report"),
    ("missing-version", "CUDA Graph replay", "99.1", "official_docs"),
)


def compare(left, right):
    sqlite_scores, pg_scores = dict(left), dict(right)
    if sqlite_scores.keys() != pg_scores.keys() or not sqlite_scores:
        raise ValueError("Backends delivered different candidate IDs")
    error = max(abs(sqlite_scores[key] - pg_scores[key]) for key in sqlite_scores)
    if error > MAX_ABS_SCORE_DELTA:
        raise ValueError("Vector scores diverged beyond float32 tolerance")
    left_top = [key for key, _ in left[:5]]
    right_top = [key for key, _ in right[:5]]
    for rank, (left_key, right_key) in enumerate(zip(left_top, right_top, strict=True)):
        if left_key != right_key and abs(sqlite_scores[left_key] - sqlite_scores[right_key]) > MAX_ABS_SCORE_DELTA:
            raise ValueError(f"Top-five ranks disagree outside ties at rank {rank + 1}")
    return {"candidates": len(sqlite_scores), "max_abs_score_delta": error,
            "sqlite_top5": left_top, "postgres_top5": right_top}


def verify(connection, corpus, vectors, model):
    from psycopg import sql

    schema = "profiler_check_" + uuid.uuid4().hex
    with connection.transaction():
        info = connection.execute("SELECT current_setting('server_version_num'), extversion FROM pg_extension "
                                  "WHERE extname='vector'").fetchone()
        if info is None:
            raise ValueError("The target database must have pgvector installed")
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        connection.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(schema)))
        primary = PgVectorBackend(connection)
        secondary = SQLiteVectors(vectors)
        all_texts = [represent(chunk, mode) for chunk in passages(corpus) for mode in ("plain", "section")]
        unique = len({text_hash(t) for t in all_texts})
        added = primary.prepare(model, all_texts)
        if not unique or added != unique or primary.prepare(model, all_texts):
            raise ValueError("The vector index is incomplete or not idempotent")
        row_count = connection.execute("SELECT count(*) FROM profiler_vectors").fetchone()[0]
        if row_count != unique:
            raise ValueError("Stored vector rows do not match the corpus")
        connection.execute("CREATE INDEX profiler_check_hnsw ON profiler_vectors USING hnsw (value vector_ip_ops)")
        connection.execute("ANALYZE profiler_vectors")
        queries = model.encode([query for _, query, _, _ in SCOPES], query=True)
        results = {}
        for (name, _, version, kind), query in zip(SCOPES, queries, strict=True):
            texts = {chunk["id"]: represent(chunk, "section") for chunk in passages(corpus, version, kind)}
            if not texts:
                if name != "missing-version":
                    raise ValueError("A validation scope unexpectedly has no matching documents")
                results[name] = {"candidates": 0}
                continue
            if name == "missing-version":
                raise ValueError("Wrong-version scope must be empty")
            results[name] = compare(secondary.rank(model.fingerprint, query, texts),
                                    primary.rank(model.fingerprint, query, texts)) | {
                                        "version": version, "kind": kind}
        try:
            primary.rank("absent_fingerprint", queries[0], {"one": all_texts[0]})
        except EvidenceError as exc:
            if exc.code != "vector_missing":
                raise
        else:
            raise ValueError("The vector query crossed model fingerprints")
        connection.execute("SET LOCAL enable_seqscan TO off")
        plan = connection.execute(
            "EXPLAIN (FORMAT JSON) SELECT text_hash FROM profiler_vectors ORDER BY value <#> %s::vector LIMIT 5",
            (literal(queries[0]),)).fetchone()[0]
        if "profiler_check_hnsw" not in json.dumps(plan):
            raise ValueError("The controlled HNSW query did not use the built index")
        connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
    return {"postgresql_server_version_num": info[0], "pgvector_version": info[1], "rows": row_count,
            "hnsw_controlled_explain": "profiler_check_hnsw",
            "exact_query_score_tolerance": MAX_ABS_SCORE_DELTA, "cross_model_scope_rejected": True,
            "scopes": results}


def main():
    import psycopg

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "vectors", "models", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    dsn = os.environ.get("PROFILER_PG_DSN")
    if not dsn:
        parser.error("Set PROFILER_PG_DSN in the operator environment")
    model = LocalModels(args.models)
    with closing(psycopg.connect(dsn, connect_timeout=5)) as connection:
        outcome = verify(connection, args.corpus, args.vectors, model)
    inputs = [args.corpus, args.vectors, args.models / "manifest.json"]
    results = {"verified_utc": datetime.now(timezone.utc).isoformat(), "model_fingerprint": model.fingerprint,
               "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}, **outcome}
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
