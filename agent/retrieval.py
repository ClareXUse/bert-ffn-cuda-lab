"""Version-filtered BM25, dense, RRF, and cross-encoder document retrieval."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import struct
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .corpus import passages
from .evidence import EvidenceError, inside
from .ranking import bm25
from .telemetry import phase, ranked_fields, telemetry_file

DIMENSIONS = 384
VECTOR = struct.Struct("<" + "f" * DIMENSIONS)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500)
    version: str | None = None
    kind: Literal["official_docs", "experiment_report", "review_case"] | None = None
    method: Literal["bm25", "dense", "rrf", "rerank"] = "rrf"
    chunking: Literal["plain", "section"] = "section"
    limit: int = Field(ge=1, le=10, default=5)


class LocalModels:
    def __init__(self, directory: Path, *, threads=6):
        import torch
        self.torch = torch
        self.root = directory.resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_bytes())
        self.fingerprint = hashlib.sha256(json.dumps(self.manifest["embed"], sort_keys=True).encode()).hexdigest()
        self.models = {}
        torch.set_num_threads(threads)

    def _load(self, kind):
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        if kind in self.models:
            return self.models[kind]
        directory = inside(self.root, kind)
        for file, expected in self.manifest[kind]["files"].items():
            path = inside(directory, file)
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if path.stat().st_size != expected["bytes"] or sha != expected["sha256"]:
                raise EvidenceError("model_integrity_error", f"Invalid {kind} model component")
        cls = AutoModel if kind == "embed" else AutoModelForSequenceClassification
        load = {"local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(directory, **load)
        model = cls.from_pretrained(directory, **load, use_safetensors=True).eval()
        self.models[kind] = tokenizer, model
        return tokenizer, model

    def encode(self, texts, *, query=False):
        tokenizer, model = self._load("embed")
        prefix = "query: " if query else "passage: "
        output = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 12):
                batch = tokenizer([prefix + t for t in texts[start:start + 12]], padding=True,
                                  truncation=True, max_length=512, return_tensors="pt")
                states = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                vectors = (states * mask).sum(dim=1) / mask.sum(dim=1)
                if vectors.shape[-1] != DIMENSIONS:
                    raise EvidenceError("vector_shape", "Unexpected embedding dimensions")
                output.extend(self.torch.nn.functional.normalize(vectors, dim=1).tolist())
        return output

    def rerank(self, query, texts):
        tokenizer, model = self._load("rerank")
        with self.torch.inference_mode():
            inputs = tokenizer([query] * len(texts), texts, max_length=512, truncation=True,
                               padding=True, return_tensors="pt")
            return model(**inputs).logits.reshape(-1).tolist()


def represent(hit, variant):
    if variant == "plain":
        return hit["body"]
    return f"{hit['source']['title']}\n{hit['section']}\n{hit['body']}"


class SQLiteVectors:
    def __init__(self, path):
        self.path = path

    def prepare(self, model, texts):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS vectors(model TEXT, text_hash TEXT, vector BLOB, PRIMARY KEY(model,text_hash))")
            hashes = {text_hash(text): text for text in texts}
            cached = {row[0] for row in db.execute("SELECT text_hash FROM vectors WHERE model=?", (model.fingerprint,))}
            missing = [(key, text) for key, text in hashes.items() if key not in cached]
            vectors = model.encode([text for _, text in missing]) if missing else []
            db.executemany("INSERT OR IGNORE INTO vectors VALUES (?, ?, ?)",
                           [(model.fingerprint, key, VECTOR.pack(*vector))
                            for (key, _), vector in zip(missing, vectors, strict=True)])
        return len(missing)

    def rank(self, fingerprint, query, texts):
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            cached = dict(db.execute("SELECT text_hash,vector FROM vectors WHERE model=?", (fingerprint,)))
        scores = {}
        for key, text in texts.items():
            value = cached.get(text_hash(text))
            if value is None:
                raise EvidenceError("vector_missing", "Run the embedding index for this corpus and model")
            scores[key] = sum(q * v for q, v in zip(query, VECTOR.unpack(value), strict=True))
        return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def rrf(rankings, smoothing=60):
    scores = {}
    for ranking in rankings:
        for rank, (key, _) in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0) + 1 / (smoothing + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def search_docs(path, vectors, models, request: SearchRequest):
    started = time.perf_counter()
    with phase("retrieval.resolve_version") as metrics:
        if request.version and re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,2}", request.version):
            metrics["requested_version"] = request.version
        hits = {hit["id"]: hit for hit in passages(path, request.version, request.kind)
                if request.version is not None or not hit["source"].get("explicit_version_only")}
        metrics["passages"] = len(hits)
        if not hits:
            metrics["error"] = "source_version_missing"
    if not hits:
        return {"status": "source_version_missing", "hits": [], "candidates": {},
                "latency_ms": (time.perf_counter() - started) * 1000}
    texts = {key: represent(hit, request.chunking) for key, hit in hits.items()}
    candidates = {}
    if request.method in ("bm25", "rrf", "rerank"):
        with phase("retrieval.bm25") as metrics:
            candidates["bm25"] = bm25(request.query, texts)[:20]
            ranked_fields(metrics, candidates["bm25"])
    if request.method in ("dense", "rrf", "rerank"):
        if not models or not vectors:
            raise EvidenceError("model_unavailable", "Dense retrieval requires the pinned model and vector store")
        with phase("retrieval.dense") as metrics:
            query = models.encode([request.query], query=True)[0]
            candidates["dense"] = vectors.rank(models.fingerprint, query, texts)[:20]
            ranked_fields(metrics, candidates["dense"])
    if request.method in ("rrf", "rerank"):
        with phase("retrieval.fusion") as metrics:
            candidates["rrf"] = rrf([candidates["bm25"], candidates["dense"]])
            ranked_fields(metrics, candidates["rrf"])
    if request.method == "rerank":
        with phase("retrieval.rerank") as metrics:
            keys = [key for key, _ in candidates["rrf"][:10]]
            logits = models.rerank(request.query, [texts[key] for key in keys])
            candidates["rerank"] = sorted(zip(keys, logits, strict=True), key=lambda row: (-row[1], row[0]))
            ranked_fields(metrics, candidates["rerank"])
    ranked = candidates[request.method]
    top = [{**hits[key], "score": score} for key, score in ranked[:request.limit]]
    return {"status": "ok" if top else "no_match", "hits": top, "candidates": candidates,
            "latency_ms": (time.perf_counter() - started) * 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--telemetry-file", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--search", help="SearchRequest JSON object")
    args = parser.parse_args()
    models = LocalModels(args.models) if args.models else None
    vectors = SQLiteVectors(args.vectors) if args.vectors else None
    if args.build:
        if not models or not vectors:
            parser.error("--build needs --models and --vectors")
        texts = [represent(hit, variant) for hit in passages(args.corpus)
                 for variant in ("plain", "section")]
        result = {"texts": len(texts), "new_vectors": vectors.prepare(models, texts),
                  "dimensions": DIMENSIONS, "model_fingerprint": models.fingerprint}
    else:
        with telemetry_file(args.telemetry_file), phase("retrieval.request"):
            result = search_docs(args.corpus, vectors, models, SearchRequest.model_validate_json(args.search))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
