"""Run the small development-set retrieval comparison and retain all ranks."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

from .corpus import passages
from .retrieval import LocalModels, SearchRequest, SQLiteVectors, represent, search_docs

MODES = (("plain", "bm25"), ("section", "bm25"), ("section", "dense"),
         ("section", "rrf"), ("section", "rerank"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-commit", required=True, help="Full Git commit of the evaluation code")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.source_commit):
        parser.error("--source-commit requires a full commit hash")
    labels = Path(__file__).with_name("dev_retrieval.json")
    tasks = json.loads(labels.read_bytes())
    models = LocalModels(args.models)
    vectors = SQLiteVectors(args.vectors)
    docs = list(passages(args.corpus))
    vectors.prepare(models, [represent(d, v) for d in docs for v in ("plain", "section")])
    models.encode(["model warmup"], query=True)
    models.rerank("model warmup", ["retrieval sample"])
    all_rows = []
    summary = []
    for chunking, method in MODES:
        rows = []
        for task in tasks:
            expected = (task["source"], task["anchor"])
            if not any((d["source"]["id"], d["anchor"]) == expected for d in docs):
                raise ValueError("Development label targets an absent section: " + task["id"])
            request = SearchRequest(query=task["query"], version="2.7", kind="official_docs",
                                    method=method, chunking=chunking)
            data = search_docs(args.corpus, vectors, models, request)
            ordered = [{"id": x["id"], "source": x["source"]["id"], "anchor": x["anchor"],
                        "url": x["url"], "score": x["score"]} for x in data["hits"]]
            first = next((i for i, hit in enumerate(ordered, 1)
                          if (hit["source"], hit["anchor"]) == expected), None)
            rows.append({"question": task["id"], "method": method, "chunking": chunking,
                         "expected_source": task["source"], "expected_anchor": task["anchor"],
                         "first_relevant_rank_at_5": first, "latency_ms": data["latency_ms"],
                         "top5": ordered, "candidates": data["candidates"]})
        latencies = sorted(row["latency_ms"] for row in rows)
        successes = sum(row["first_relevant_rank_at_5"] is not None for row in rows)
        summary.append({"method": method, "chunking": chunking, "n": len(rows),
                        "hits_at_5": successes, "recall_at_5": successes / len(rows),
                        "mrr_at_5": mean(1 / rank if (rank := row["first_relevant_rank_at_5"]) else 0
                                         for row in rows),
                        "p50_ms": latencies[math.ceil(.50 * len(rows)) - 1],
                        "p95_ms": latencies[math.ceil(.95 * len(rows)) - 1]})
        all_rows.extend(rows)
    request = SearchRequest(query="CUDA synchronization", version="2.5", kind="official_docs",
                            method="rerank")
    missing = search_docs(args.corpus, vectors, models, request)["status"]
    if missing != "source_version_missing":
        raise ValueError("Wrong-version query returned evidence")
    result = {"executed_utc": datetime.now(timezone.utc).isoformat(), "source_commit": args.source_commit,
              "device": "CPU (RTX 3090 development host, WSL2)",
              "threads": models.torch.get_num_threads(), "labels_sha256": sha256(labels),
              "embedding_model_fingerprint": models.fingerprint,
              "corpus_sha256": sha256(args.corpus), "vector_store_sha256": sha256(args.vectors),
              "embedding_dimensions": 384, "corpus_passages": len(docs),
              "runtime": {"torch": models.torch.__version__, "rrf_k": 60, "cross_encoder_candidates": 10},
              "wrong_version_status": missing, "summary": summary, "runs": all_rows}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
