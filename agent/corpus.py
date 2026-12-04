"""Build an incremental, versioned corpus from a bounded source manifest."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, build_opener

from .evidence import EvidenceError, inside

LICENSE_URL = "https://github.com/pytorch/pytorch/blob/e2d141dbde55c2a4370fac5165b0561b6af4798b/LICENSE"
DEFAULT = Path(__file__).with_name("corpus_sources.json")
DOC_URL = re.compile(r"https://docs\.pytorch\.org/docs/(?:2\.6/profiler|2\.7/(?:profiler|benchmark_utils|"
                     r"notes/(?:cuda|numerical_accuracy)))\.html")
LOCAL_SOURCES = {
    "experiment_report": "reports/round02/3090-validation/REPORT.md",
    "review_case": "reports/protocol-review-20261202/REVIEW.md",
}
BLOCKS = {"p", "pre", "li", "dt", "dd", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Article(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.active = False
        self.block = None
        self.anchor = ""
        self.label = ""
        self.parts = []
        self.sections = []
        self.suppress_link = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "article" and attributes.get("id") == "pytorch-article":
            self.active = True
        if self.active and tag == "a" and "headerlink" in attributes.get("class", "").split():
            href = attributes.get("href", "")
            if self.block and href.startswith("#"):
                self.anchor = href[1:]
            self.suppress_link = True
        if not self.active or tag not in BLOCKS:
            return
        self.flush()
        self.block = tag
        if tag == "dt" and attributes.get("id"):
            self.anchor = attributes["id"]
        elif re.fullmatch(r"h[1-6]", tag):
            self.anchor = attributes.get("id", "")

    def handle_endtag(self, tag):
        if not self.active:
            return
        if tag == "a":
            self.suppress_link = False
        if tag == self.block or tag == "article":
            self.flush()
        if tag == "article":
            self.active = False

    def handle_data(self, text):
        if self.active and self.block and not self.suppress_link:
            self.parts.append(text)

    def flush(self):
        if not self.block:
            return
        tag = self.block
        text = "".join(self.parts)
        text = text.strip("\n") if tag == "pre" else text.strip()
        self.block = None
        self.parts.clear()
        if not text:
            return
        if tag != "pre":
            text = " ".join(text.replace("¶", "").split())
        if re.fullmatch(r"h[1-6]", tag) or tag == "dt":
            self.label = text
        self.sections.append((self.anchor, self.label, text))


def markdown_sections(text):
    heading = ""
    anchor = ""
    code = False
    lines = []
    for line in text.splitlines():
        if line.startswith("```"):
            code = not code
        if not code and line.startswith("#"):
            if lines:
                yield anchor, heading, "\n".join(lines).strip()
            heading = line.lstrip("# ")
            anchor = re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
            lines = []
        else:
            lines.append(line)
    if lines:
        yield anchor, heading, "\n".join(lines).strip()


def chunks(sections):
    paragraphs = []
    previous = None
    for anchor, heading, body in sections:
        key = anchor, heading
        if previous is not None and (previous != key or sum(map(len, paragraphs)) + len(body) > 1400):
            yield *previous, "\n\n".join(paragraphs)
            paragraphs = []
        if body:
            paragraphs.append(body)
        previous = key
    if paragraphs:
        yield *previous, "\n\n".join(paragraphs)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def article_digest(sections):
    return digest(json.dumps(sections, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def official_doc_url(url, version):
    return DOC_URL.fullmatch(url) and url.startswith(f"https://docs.pytorch.org/docs/{version}/")


def profiler_26_registration():
    return json.loads(Path(__file__).with_name("profiler-docs-26.json").read_bytes())


def profiler_251_registration():
    return json.loads(Path(__file__).with_name("profiler-docs-251.json").read_bytes())


def profiler_upstream_registration(version):
    if version == "2.5.1":
        return profiler_251_registration()
    if version == "1.11.0":
        return json.loads(Path(__file__).with_name("profiler-docs-111.json").read_bytes())
    return None


def upstream_doc(spec):
    registration = profiler_upstream_registration(spec["version"])
    if registration is None:
        return None
    for row in registration["documents"]:
        if row["source"] == spec:
            expected = f"pytorch/pytorch/{registration['commit']}/{row['path']}"
            return f"https://raw.githubusercontent.com/{expected}", row
    return None


def official_doc_download(spec):
    if official_doc_url(spec["url"], spec["version"]):
        return spec["url"]
    if match := upstream_doc(spec):
        return match[0]
    raise EvidenceError("source_not_allowed", "Official documentation URL not in the allowlist")


def read_source(spec, root, cache, offline):
    if spec["kind"] == "official_docs":
        download = official_doc_download(spec)
        upstream = upstream_doc(spec)
        key = digest(spec["url"].encode()) + ".html"
        path = cache / key
        if not offline:
            with build_opener(NoRedirect).open(download, timeout=25) as response:
                raw = response.read(1_500_001)
            if len(raw) > 1_500_000:
                raise EvidenceError("source_too_large", "Official document exceeds the fetch budget")
            path.write_bytes(raw)
        raw = path.read_bytes()
        if len(raw) > 1_500_000:
            raise EvidenceError("source_too_large", "Official document exceeds the fetch budget")
        fetched = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        if upstream:
            _, entry = upstream
            if digest(raw) != entry["article"]["source_digest"]:
                raise EvidenceError("integrity_error", "Pinned upstream source bytes differ")
            lines = raw.decode("utf-8").splitlines()
            sections = [(f"L{row['start']}-L{row['end']}", row["title"],
                         "\n".join(lines[row["start"] - 1:row["end"]]).strip("\n")) for row in entry["sections"]]
            return raw, sections, LICENSE_URL, fetched
        article = Article()
        article.feed(raw.decode("utf-8"))
        return raw, article.sections, LICENSE_URL, fetched
    if LOCAL_SOURCES.get(spec["kind"]) != spec.get("file"):
        raise EvidenceError("source_not_allowed", "Local source is not registered")
    if not re.fullmatch(r"[0-9a-f]{40}", spec["version"]):
        raise EvidenceError("invalid_version", "Local sources require pinned Git commits")
    expected = ("https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/"
                + spec["version"] + "/" + spec["file"])
    if spec["url"] != expected:
        raise EvidenceError("invalid_version", "Local source URL does not match its Git commit")
    raw = inside(root, spec["file"]).read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != spec.get("sha256"):
        raise EvidenceError("integrity_error", "Local source hash does not match pinned content")
    return raw, list(markdown_sections(raw.decode("utf-8"))), "project source repository", None


def update(path, root, cache, specs, *, offline=False, pinned_articles=None):
    root = root.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    active = []
    changes = {"added": 0, "unchanged": 0, "retired": 0}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, source TEXT, metadata TEXT, active INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, document TEXT, anchor TEXT, section TEXT, body TEXT)")
        former = {row[0] for row in db.execute("SELECT id FROM documents WHERE active=1")}
        seen = set()
        for spec in specs:
            if spec["id"] in seen:
                raise EvidenceError("duplicate_source", "Repeated source ID")
            seen.add(spec["id"])
            raw, sections, license_ref, fetched = read_source(spec, root, cache, offline)
            fingerprint = digest(json.dumps(spec, sort_keys=True).encode() + b":split-v2:" + raw)
            document = f"{spec['id']}:{fingerprint}"
            provenance = {"source_digest": digest(raw)}
            pin = (pinned_articles or {}).get(spec["id"])
            if pin is not None:
                article_hash = article_digest(sections)
                if (spec["kind"] != "official_docs" or spec["url"] != pin["url"]
                    or spec["version"] != pin["version"]
                    or not re.fullmatch(re.escape(spec["id"]) + r":[0-9a-f]{64}", pin["revision_id"])
                    or not re.fullmatch(r"[0-9a-f]{64}", pin["source_digest"])
                    or article_hash != pin["article_sha256"]):
                    raise EvidenceError("integrity_error", f"Registered article differs for {spec['id']}")
                document = pin["revision_id"]
                provenance = {"source_digest": pin["source_digest"], "observed_source_digest": digest(raw),
                              "article_sha256": article_hash}
            active.append(document)
            if db.execute("SELECT 1 FROM documents WHERE id=?", (document,)).fetchone():
                changes["unchanged"] += 1
                continue
            blocks = list(chunks(sections))
            if not blocks:
                raise EvidenceError("empty_source", f"No section content in {spec['id']}")
            meta = {**spec, **provenance, "fetched_or_indexed_utc": fetched or now,
                    "license_source": license_ref, "chunks": len(blocks)}
            db.execute("INSERT INTO documents VALUES (?, ?, ?, 0)",
                       (document, spec["id"], json.dumps(meta, ensure_ascii=False)))
            for i, (anchor, section, body) in enumerate(blocks):
                db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                           (f"{document}:{i}", document, anchor, section, body))
            changes["added"] += 1
        db.execute("UPDATE documents SET active=0 WHERE active=1")
        db.executemany("UPDATE documents SET active=1 WHERE id=?", [(item,) for item in active])
        changes["retired"] = len(former - set(active))
        manifest = [{"revision_id": key, "active": bool(current), **json.loads(data)}
                    for key, data, current in db.execute("SELECT id, metadata, active FROM documents ORDER BY id")]
    return {"changes": changes, "documents": manifest}


def passages(path, version=None, kind=None):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT c.id, c.anchor, c.section, c.body, d.metadata
                            FROM chunks c JOIN documents d ON d.id=c.document
                            WHERE d.active=1 ORDER BY c.id""")
        for id_, anchor, section, body, metadata in rows:
            doc = json.loads(metadata)
            if version is not None and version != doc["version"]:
                continue
            if kind is not None and kind != doc["kind"]:
                continue
            url = doc["url"] + ("#" + quote(anchor, safe="._-") if anchor else "")
            yield {"id": id_, "anchor": anchor, "section": section, "body": body, "source": doc, "url": url}


def expand_section(path, chunk_id, limit=3):
    """Return bounded neighboring chunks from the same immutable parent section."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT document, anchor, section, rowid FROM chunks WHERE id=?",
                         (chunk_id,)).fetchone()
        if row is None:
            raise EvidenceError("unknown_evidence", "Section chunk was not found")
        document, anchor, section, row_number = row
        return [{"id": key, "body": body} for key, body in db.execute(
            """SELECT id, body FROM chunks WHERE document=? AND anchor=? AND section=?
               ORDER BY abs(rowid-?), rowid LIMIT ?""",
            (document, anchor, section, row_number, max(1, min(limit, 5))))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    specs = json.loads(args.config.read_text(encoding="utf-8"))
    result = update(args.db, Path.cwd(), args.cache, specs, offline=args.offline)
    args.manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["changes"]))


if __name__ == "__main__":
    main()
