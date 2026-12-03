"""Rebuild demo indexes from registered Git publications and the PyTorch corpus."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from .claim_verification import official_document_sections, official_facts, snapshot_digests
from .code_index import build_code_index
from .corpus import DEFAULT, DOC_URL, digest, passages, update
from .evidence import EvidenceCatalog, LAPTOP_COHORT, LAPTOP_PROTOCOL, Publication, ROUND_TWO, index, inside
from .native_baseline import PUBLICATIONS as NATIVE_PUBLICATIONS, index as index_native

CONTROLLED = Publication(root="reports/protocol-retest-20261202", commit="cc6703e5b621d5d30a3e3b7b9178a198086d5f7e",
                         cohort="3090-p00-20261202-02", prefix="3090-p00-20261202-02")
LAPTOP = tuple(Publication(root="reports/round02/4070-validation", commit=ROUND_TWO.commit,
                          cohort=LAPTOP_COHORT, prefix=shape, protocol_override=LAPTOP_PROTOCOL)
               for shape in ("encoder-b1-s512", "ffn-b1-s128"))
PUBLICATIONS = (ROUND_TWO, CONTROLLED, *LAPTOP)
ARTICLE_PINS = Path(__file__).with_name("corpus-article-pins.json")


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
        raise ValueError("Document content differs from the registered snapshot")
    proofs = {row["id"]: row for fact in official_facts().values() for row in fact["proofs"]}
    sections = official_document_sections()
    if set(sections) != {row["url"] for row in proofs.values()}:
        raise ValueError("Registered documentation sections differ from the declared fact anchors")
    observed = {url: [] for url in sections}
    found = set()
    for passage in passages(corpus, "2.7", "official_docs"):
        proof = proofs.get(passage["id"])
        if passage["url"] in observed:
            observed[passage["url"]].append(passage["id"])
        if (proof and proof["url"] == passage["url"] and proof["source_digest"] == passage["source"]["source_digest"] and
            proof["excerpt_sha256"] == sha256(passage["body"][:1200].encode()).hexdigest()):
            found.add(passage["id"])
    if found != set(proofs):
        raise ValueError("A registered claim paragraph did not match the rebuilt corpus")
    if {url: sorted(ids) for url, ids in observed.items()} != sections:
        raise ValueError("Registered documentation section membership differs from the rebuilt corpus")
    return len(matched), len(found)


def download_with_curl(cache, specs):
    cache.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        if spec["kind"] != "official_docs":
            continue
        url = spec["url"]
        if not DOC_URL.fullmatch(url) or spec["version"] != "2.7":
            raise ValueError("Unexpected official documentation URL")
        target = cache / (digest(url.encode()) + ".html")
        result = subprocess.run(
            ["curl", "-q", "--silent", "--show-error", "--fail", "--proto", "=https",
             "--max-time", "25", "--max-filesize", "1500000", "--write-out", "%{http_code}", url],
            check=True, capture_output=True, timeout=30,
        )
        if not result.stdout.endswith(b"200") or len(result.stdout) > 1_500_003:
            raise ValueError(f"Expected a bounded HTTP 200 response for {url}")
        with target.open("xb") as stream:
            stream.write(result.stdout[:-3])


def prepare(repo, output, cache, offline, docs_via_curl=False):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    archived = set()
    for publication in (*PUBLICATIONS, *NATIVE_PUBLICATIONS):
        key = publication.commit, publication.root
        if key not in archived:
            archive_publication(repo, output, publication)
            archived.add(key)
    evidence = output / "evidence.sqlite"
    counts = index(output, evidence, PUBLICATIONS)
    native_counts = index_native(output, evidence)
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
    if docs_via_curl:
        download_with_curl(cache, spec)
    pins = json.loads(ARTICLE_PINS.read_bytes())
    docs = update(corpus, sources, cache, spec, offline=offline or docs_via_curl, pinned_articles=pins)
    documents, proofs = verify_documents(corpus, docs)
    source_hashes = [{key: row[key] for key in
                      ("url", "version", "revision_id", "source_digest", "observed_source_digest", "article_sha256")}
                     for row in docs["documents"] if row["kind"] == "official_docs"]
    result = {**counts, **native_counts, "registered_runs": counts["runs"] + native_counts["native_timing_cases"]
              + native_counts["native_profiles"] + native_counts["native_failed_profiles"],
              **code, "verified_document_sources": documents, "verified_claim_paragraphs": proofs,
              "publications": [item.model_dump(exclude_none=True) for item in (*PUBLICATIONS, *NATIVE_PUBLICATIONS)],
              "fetched_live_docs": not offline, "verified_articles": source_hashes}
    (output / "prepare-summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--doc-cache", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline-docs", action="store_true")
    mode.add_argument("--docs-via-curl", action="store_true")
    args = parser.parse_args()
    if args.offline_docs and args.doc_cache is None:
        parser.error("--offline-docs requires --doc-cache")
    if args.docs_via_curl and args.doc_cache is not None:
        parser.error("--docs-via-curl uses a fresh dedicated cache under --output")
    result = prepare(args.repo, args.output, args.doc_cache or args.output / "doc-cache",
                     args.offline_docs, args.docs_via_curl)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
