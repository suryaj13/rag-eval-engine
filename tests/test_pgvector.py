"""pgvector backend. Argument checks run everywhere; the rest needs a Postgres with the `vector`
extension at RAGEVAL_PG_DSN (CI starts one as a service container) and is skipped without it."""

import os
import zlib

import numpy as np
import pytest

from rageval.chunking import Chunk
from rageval.embed import HashingEmbedder
from rageval.evaluate import build_index, evaluate, load_jsonl, make_index
from rageval.index import InMemoryIndex
from rageval.pgvector_index import PgVectorIndex

DSN = os.environ.get("RAGEVAL_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="set RAGEVAL_PG_DSN to run pgvector tests")
SAMPLE = "data/sample/"


class FixedEmbedder:
    """Deterministic random unit vectors keyed by text, so exact and HNSW can be compared on
    data with no ties."""

    def __init__(self, dim: int = 16):
        self.dim, self.name = dim, f"fixed-{dim}"

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.random.default_rng(zlib.crc32(t.encode())).standard_normal(self.dim)
            out.append(v / np.linalg.norm(v))
        return np.asarray(out, dtype=np.float32)


# ---- argument checks (no database) ---------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"mode": "ivfflat"}, "mode"),
        ({"m": 1}, "m must be"),
        ({"ef_search": 0}, "ef_construction and ef_search"),
        ({"table": "chunks; DROP TABLE x"}, "table name"),
        ({"table": "Upper"}, "table name"),
    ],
)
def test_rejects_bad_arguments_before_connecting(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        PgVectorIndex(HashingEmbedder(), dsn="postgresql://nobody@127.0.0.1:1/none", **kwargs)


def test_needs_a_dsn(monkeypatch):
    monkeypatch.delenv("RAGEVAL_PG_DSN", raising=False)
    with pytest.raises(ValueError, match="RAGEVAL_PG_DSN"):
        PgVectorIndex(HashingEmbedder())


@pytest.mark.parametrize("spec", ["pgvector:bm25", "pgvector:", "pgvector-exact:hybrid:a+b"])
def test_make_index_rejects_non_dense_specs(spec):
    with pytest.raises(ValueError, match="dense embedder"):
        make_index(spec)


# ---- against a real Postgres ---------------------------------------------------------------


@pytest.fixture
def corpus_chunks():
    from rageval.chunking import chunk_text

    return [c for d in load_jsonl(SAMPLE + "corpus.jsonl") for c in chunk_text(d["id"], d["text"])]


@needs_pg
def test_exact_matches_in_memory_search(corpus_chunks):
    emb = HashingEmbedder()
    mem = InMemoryIndex(emb)
    mem.add(corpus_chunks)
    with PgVectorIndex(emb, dsn=DSN, table="t_exact", mode="exact") as pg:
        pg.add(corpus_chunks)
        assert len(pg) == len(corpus_chunks)
        for q in ["what is bm25", "how does a cross-encoder rerank", "poker regret"]:
            a, b = mem.search(q, k=5), pg.search(q, k=5)
            assert [h.score for h in b] == pytest.approx([h.score for h in a], abs=1e-5)
            # Hashed bag-of-words has exact ties; Postgres and numpy may break them differently,
            # so ids must agree only for hits scoring strictly above the k-th score.
            cut = a[-1].score + 1e-5
            assert {h.chunk.id for h in b if h.score > cut} == {
                h.chunk.id for h in a if h.score > cut
            }


@needs_pg
def test_hnsw_uses_the_index_and_exact_flag_bypasses_it():
    # Large enough that the planner prefers the index over a sort, even with fresh statistics.
    chunks = [Chunk(f"d{i}#0", f"d{i}", f"text {i}") for i in range(3000)]
    with PgVectorIndex(FixedEmbedder(), dsn=DSN, table="t_plan", mode="hnsw") as pg:
        pg.add(chunks)
        pg._conn.execute("ANALYZE t_plan")
        assert "Index Scan using t_plan_hnsw" in pg.explain("q")
        plan = pg.explain("q", exact=True)
        assert "Seq Scan" in plan and "Index Scan" not in plan
        # Wide beam over 300 points should recover the exact top-10.
        exact = [h.chunk.id for h in pg.search("query", k=10, exact=True)]
        approx = [h.chunk.id for h in pg.search("query", k=10, ef=200)]
        assert len(set(approx) & set(exact)) >= 9


@needs_pg
def test_ef_search_is_scoped_to_one_query():
    with PgVectorIndex(FixedEmbedder(), dsn=DSN, table="t_ef", mode="hnsw") as pg:
        pg.add([Chunk(f"d{i}#0", f"d{i}", f"t{i}") for i in range(20)])
        pg.search("q", k=3, ef=123)
        (default,) = pg._conn.execute("SHOW hnsw.ef_search").fetchone()
        assert default == "40"  # pgvector's default, not the 123 set inside the search
        with pytest.raises(ValueError, match="ef must be"):
            pg.search("q", k=3, ef=-1)


@needs_pg
def test_empty_index_dim_mismatch_and_drop():
    pg = PgVectorIndex(FixedEmbedder(16), dsn=DSN, table="t_misc", mode="exact")
    assert pg.search("anything") == [] and pg.explain("anything") == ""
    pg.add([Chunk("a#0", "a", "alpha")])
    pg.embedder = FixedEmbedder(8)
    with pytest.raises(ValueError, match="dim 8 != table dim 16"):
        pg.add([Chunk("b#0", "b", "beta")])
    assert len(pg) == 1
    conn_check = pg._conn
    pg.close(drop=True)
    assert conn_check.closed
    pg.close()  # idempotent
    import psycopg

    with psycopg.connect(DSN) as c:
        assert c.execute("SELECT to_regclass('t_misc')").fetchone()[0] is None


@needs_pg
def test_reindex_after_bulk_load_keeps_results():
    chunks = [Chunk(f"d{i}#0", f"d{i}", f"x{i}") for i in range(100)]
    with PgVectorIndex(FixedEmbedder(), dsn=DSN, table="t_reidx", mode="hnsw") as pg:
        pg.add(chunks)
        before = [h.chunk.id for h in pg.search("z", k=5, ef=100)]
        pg.reindex()
        (n,) = pg._conn.execute(
            "SELECT count(*) FROM pg_indexes WHERE indexname = 't_reidx_hnsw'"
        ).fetchone()
        assert n == 1
        assert [h.chunk.id for h in pg.search("z", k=5, ef=100)] == before


@needs_pg
def test_eval_harness_runs_on_pgvector(monkeypatch):
    monkeypatch.setenv("RAGEVAL_PG_DSN", DSN)
    corpus, queries = load_jsonl(SAMPLE + "corpus.jsonl"), load_jsonl(SAMPLE + "queries.jsonl")
    base = evaluate(build_index(corpus, "hashing-512", 50, 10), queries)
    exact = build_index(corpus, "pgvector-exact:hashing-512", 50, 10)
    hnsw = build_index(corpus, "pgvector:hashing-512", 50, 10)
    assert exact.table != hnsw.table  # two pgvector retrievers in one run must not collide
    for idx in (exact, hnsw):
        r = evaluate(idx, queries)
        assert (r.recall_at_5, r.recall_at_10) == (base.recall_at_5, base.recall_at_10)
        # MRR can move by a tie-break between equal-score chunks (see the exact-match test).
        assert r.mrr == pytest.approx(base.mrr, abs=0.02)
        idx.close(drop=True)
