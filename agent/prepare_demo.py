"""Rebuild demo indexes from registered Git publications and the PyTorch corpus."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from .claim_verification import official_facts, snapshot_digests
from .code_index import build_code_index
from .corpus import DEFAULT, passages, update
from .evidence import EvidenceCatalog, Publication, ROUND_TWO, index, inside

CONTROLLED = Publication(root="reports/protocol-retest-20261202", commit="cc6703e5b621d5d30a3e3b7b9178a198086d5f7e",
                         cohort="3090-p00-20261202-02", prefix="3090-p00-20261202-02")


def archive_publication(repo, output, publication):
    raw = subprocess.check_output(["git", "archive", "--format=tar", publication.commit, "--", publication.root],
                                  cwd=repo, timeout=45)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or not member.name.startswith(publication.root + "/"):
                raise ValueError("Unexpected path in the registered publication")
            destination = inside(output, member.name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)


def verify_documents(corpus, manifest):
    expected = snapshot_digests()
    matched = {row["url"] for row in manifest["documents"] if row["active"]
               and expected.get(row["url"]) == (row["version"], row["source_digest"])}
    if matched != set(expected):
        raise ValueError("Document content differs from the registered snapshot. Use the matching local documentation cache.")
    proofs = {row["id"]: row for fact in official_facts().values() for row in fact["proofs"]}
    found = set()
    for passage in passages(corpus, "2.7", "official_docs"):
        proof = proofs.get(passage["id"])
        if (proof and proof["url"] == passage["url"] and
            proof["excerpt_sha256"] == sha256(passage["body"][:1200].encode()).hexdigest()):
            found.add(passage["id"])
    if found != set(proofs):
        raise ValueError("A registered claim paragraph did not match the rebuilt corpus")
    return len(matched), len(found)


def prepare(repo, output, cache, offline):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for publication in (ROUND_TWO, CONTROLLED):
        archive_publication(repo, output, publication)
    evidence = output / "evidence.sqlite"
    counts = index(output, evidence, [ROUND_TWO, CONTROLLED])
    code = build_code_index(evidence, repo, EvidenceCatalog(output, evidence))
    spec = json.loads(DEFAULT.read_bytes())
    sources = output / "corpus-input"
    for row in spec:
        if row["kind"] == "official_docs":
            continue
        destination = inside(sources, row["file"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = subprocess.check_output(["git", "show", f"{row['version']}:{row['file']}"], cwd=repo, timeout=15)
        destination.write_bytes(content)
    corpus = output / "corpus.sqlite"
    docs = update(corpus, sources, cache, spec, offline=offline)
    documents, proofs = verify_documents(corpus, docs)
    result = {**counts, **code, "verified_document_sources": documents, "verified_claim_paragraphs": proofs,
              "publications": [item.model_dump() for item in (ROUND_TWO, CONTROLLED)],
              "fetched_live_docs": not offline}
    (output / "prepare-summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--doc-cache", type=Path)
    parser.add_argument("--offline-docs", action="store_true")
    args = parser.parse_args()
    if args.offline_docs and args.doc_cache is None:
        parser.error("--offline-docs requires --doc-cache")
    result = prepare(args.repo, args.output, args.doc_cache or args.output / "doc-cache", args.offline_docs)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
