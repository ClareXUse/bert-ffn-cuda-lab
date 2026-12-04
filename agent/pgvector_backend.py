"""Optional deployment adapter. The operator supplies a PostgreSQL connection."""

from .evidence import EvidenceError
from .retrieval import DIMENSIONS, text_hash


def literal(values):
    if len(values) != DIMENSIONS:
        raise EvidenceError("vector_shape", "Unexpected embedding dimensions")
    return "[" + ",".join(str(float(value)) for value in values) + "]"


class PgVectorBackend:
    """Exact ranking with the same scope and score as the SQLite fallback."""

    def __init__(self, connection):
        self.connection = connection

    def prepare(self, model, texts):
        with self.connection.transaction(), self.connection.cursor() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS profiler_vectors(
                           model TEXT, text_hash TEXT, value vector(384),
                           PRIMARY KEY(model,text_hash))""")
            db.execute("SELECT text_hash FROM profiler_vectors WHERE model=%s", (model.fingerprint,))
            cached = {row[0] for row in db}
            missing = [(key, text) for key, text in {text_hash(t): t for t in texts}.items()
                       if key not in cached]
            encodings = model.encode([text for _, text in missing]) if missing else []
            db.executemany("""INSERT INTO profiler_vectors VALUES (%s,%s,%s::vector)
                              ON CONFLICT DO NOTHING""",
                           [(model.fingerprint, key, literal(value))
                            for (key, _), value in zip(missing, encodings, strict=True)])
        return len(missing)

    def rank(self, fingerprint, query, texts):
        keys = {key: text_hash(text) for key, text in texts.items()}
        with self.connection.cursor() as db:
            db.execute("""SELECT text_hash, -(value <#> %s::vector)
                          FROM profiler_vectors WHERE model=%s AND text_hash=ANY(%s)""",
                       (literal(query), fingerprint, sorted(set(keys.values()))))
            scores = dict(db)
        if any(digest not in scores for digest in keys.values()):
            raise EvidenceError("vector_missing", "Run the embedding index for this corpus and model")
        return sorted(((key, scores[digest]) for key, digest in keys.items()),
                      key=lambda row: (-row[1], row[0]))
