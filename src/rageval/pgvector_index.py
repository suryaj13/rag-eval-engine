"""Postgres + pgvector backend: the same chunks and embeddings, stored and searched in a database.

`InMemoryIndex` and `HNSWIndex` keep vectors in process memory. This keeps them in a Postgres
table with a `vector(dim)` column, which is what a deployed RAG service would actually use:

* `exact` mode leaves the table without a vector index, so `ORDER BY embedding <=> q` is a
  sequential scan that scores every row (pgvector's exact search).
* `hnsw` mode adds `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)` with the given
  `m` / `ef_construction`, and each query sets `hnsw.ef_search` for its own transaction.
  `search(..., exact=True)` turns index scans off for one query, so exact and approximate
  results can be compared on the same table.

`<=>` is pgvector's cosine distance, so the returned score is `1 - distance`, the same cosine
similarity the in-memory indexes return. Needs `pip install -e ".[pg]"` and a Postgres with the
`vector` extension; the connection string comes from the `dsn` argument or `RAGEVAL_PG_DSN`.
"""

from __future__ import annotations

import os
import re

import numpy as np

from .chunking import Chunk
from .embed import Embedder
from .index import Hit

DSN_ENV = "RAGEVAL_PG_DSN"
_TABLE_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
MODES = ("exact", "hnsw")


def _safe_table(name: str) -> str:
    """Lowercase, letters/digits/underscore, <= 63 chars (Postgres' identifier limit)."""
    if not _TABLE_RE.match(name):
        raise ValueError(f"table name must match {_TABLE_RE.pattern}, got {name!r}")
    return name


class PgVectorIndex:
    """Same interface as `InMemoryIndex` (add chunks, search text), backed by Postgres+pgvector.

    The table is dropped and recreated on construction, so an index object always starts empty,
    like the in-memory ones. Call `close()` (or use it as a context manager) when done;
    `drop=True` there also removes the table.
    """

    def __init__(
        self,
        embedder: Embedder,
        dsn: str | None = None,
        table: str = "rageval_chunks",
        mode: str = "hnsw",
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int = 40,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if m < 2:
            raise ValueError("m must be >= 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")
        dsn = dsn or os.environ.get(DSN_ENV)
        if not dsn:
            raise ValueError(f"no Postgres connection string: pass dsn= or set {DSN_ENV}")
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise ImportError('pgvector backend needs: pip install -e ".[pg]"') from e

        self.embedder = embedder
        self.table = _safe_table(table)
        self.mode, self.m, self.ef_construction, self.ef_search = mode, m, ef_construction, ef_search
        self.name = (
            f"{embedder.name} pgvector-hnsw(M={m}, ef={ef_search})"
            if mode == "hnsw"
            else f"{embedder.name} pgvector-exact"
        )
        self.dim: int | None = None
        self._n = 0
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._conn.execute(f"DROP TABLE IF EXISTS {self.table}")

    # ---- lifecycle -------------------------------------------------------------------------

    def close(self, drop: bool = False) -> None:
        if self._conn.closed:
            return
        if drop:
            self._conn.execute(f"DROP TABLE IF EXISTS {self.table}")
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close(drop=True)

    def __len__(self) -> int:
        return self._n

    # ---- writes ----------------------------------------------------------------------------

    def _create(self, dim: int) -> None:
        self.dim = dim
        self._conn.execute(
            f"CREATE TABLE {self.table} (id bigserial PRIMARY KEY, chunk_id text NOT NULL, "
            f"doc_id text NOT NULL, body text NOT NULL, embedding vector({dim}) NOT NULL)"
        )
        if self.mode == "hnsw":
            # Built on the empty table and maintained on insert, like a live service would.
            # (Bulk-loading first and indexing after is faster; `reindex()` does that.)
            self._create_hnsw()

    def _create_hnsw(self) -> None:
        self._conn.execute(
            f"CREATE INDEX {self.table}_hnsw ON {self.table} USING hnsw "
            f"(embedding vector_cosine_ops) WITH (m = {self.m}, "
            f"ef_construction = {self.ef_construction})"
        )

    def reindex(self) -> None:
        """Drop and rebuild the HNSW index over the rows already loaded (bulk-load path)."""
        if self.mode != "hnsw" or self.dim is None:
            return
        self._conn.execute(f"DROP INDEX IF EXISTS {self.table}_hnsw")
        self._create_hnsw()

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = np.asarray(self.embedder.embed([c.text for c in chunks]), dtype=np.float32)
        if self.dim is None:
            self._create(vecs.shape[1])
        elif vecs.shape[1] != self.dim:
            raise ValueError(f"embedding dim {vecs.shape[1]} != table dim {self.dim}")
        with self._conn.cursor() as cur, cur.copy(
            f"COPY {self.table} (chunk_id, doc_id, body, embedding) FROM STDIN WITH (FORMAT BINARY)"
        ) as copy:
            copy.set_types(["text", "text", "text", "vector"])
            for c, v in zip(chunks, vecs):
                copy.write_row((c.id, c.doc_id, c.text, v))
        self._n += len(chunks)

    # ---- reads -----------------------------------------------------------------------------

    def _run(self, query: str, k: int, ef: int | None, exact: bool, explain: bool) -> list[tuple]:
        ef = ef or self.ef_search
        if ef < 1:
            raise ValueError("ef must be >= 1")
        q = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        sql = (
            f"SELECT chunk_id, doc_id, body, embedding <=> %s AS dist FROM {self.table} "
            "ORDER BY dist LIMIT %s"
        )
        with self._conn.transaction(), self._conn.cursor() as cur:
            # SET LOCAL lasts until the end of this transaction only.
            if exact:
                cur.execute("SET LOCAL enable_indexscan = off")
            elif self.mode == "hnsw":
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef)}")
            cur.execute(("EXPLAIN " if explain else "") + sql, (q, k))
            return cur.fetchall()

    def search(
        self, query: str, k: int = 10, ef: int | None = None, exact: bool = False
    ) -> list[Hit]:
        """Top-k chunks by cosine similarity. `ef` overrides `ef_search` for this query;
        `exact=True` forces a sequential scan even when an HNSW index exists."""
        if self.dim is None or k <= 0:
            return []
        rows = self._run(query, k, ef, exact, explain=False)
        return [Hit(Chunk(cid, did, body), 1.0 - float(d)) for cid, did, body, d in rows]

    def explain(self, query: str, k: int = 10, exact: bool = False) -> str:
        """The plan Postgres picks for exactly the query `search` runs (vector literal elided),
        to check whether the HNSW index is used."""
        if self.dim is None:
            return ""
        rows = self._run(query, k, None, exact, explain=True)
        return "\n".join(re.sub(r"'\[[^\]]*\]'", "'[...]'", r[0]) for r in rows)
