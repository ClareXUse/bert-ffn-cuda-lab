"""Deterministic lexical ranking shared by document and code retrieval."""

from collections import Counter
import math
import re

WORDS = re.compile(r"[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*|[\u3400-\u9fff]+")


def tokens(text):
    for match in WORDS.findall(text.lower()):
        if "\u3400" <= match[0] <= "\u9fff":
            yield from match
            yield from (match[i:i + 2] for i in range(len(match) - 1))
        else:
            yield match
            if "." in match or "_" in match:
                yield from re.split(r"[._]+", match)


def bm25(query, docs):
    """Return (identifier, BM25 score) in stable descending order."""
    query = set(tokens(query))
    terms = {key: Counter(tokens(text)) for key, text in docs.items()}
    if not terms or not query:
        return []
    lengths = {key: sum(counts.values()) for key, counts in terms.items()}
    mean_length = max(sum(lengths.values()) / len(terms), 1)
    idf = {}
    for word in query:
        df = sum(word in counts for counts in terms.values())
        idf[word] = math.log(1 + (len(terms) - df + .5) / (df + .5))
    result = []
    for key, counts in terms.items():
        k1, b = 1.2, .75
        norm = k1 * (1 - b + b * lengths[key] / mean_length)
        score = sum(idf[word] * counts[word] * (k1 + 1) / (counts[word] + norm)
                    for word in sorted(query) if counts[word])
        if score > 0:
            result.append((key, score))
    return sorted(result, key=lambda row: (-row[1], row[0]))
