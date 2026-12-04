# rag-eval-engine

![ci](https://github.com/suryaj13/rag-eval-engine/actions/workflows/ci.yml/badge.svg)

**RAG you can measure.** Most RAG demos never check whether retrieval works. This one ships with the eval harness first: recall@k, MRR, nDCG, latency, and reranker ablations, plus an MCP server so Claude or Cursor can query the index directly.

## results

Sample set (8 docs, 8 labeled queries), doc-level scoring:

| config | recall@5 | recall@10 | MRR | nDCG@10 | p50 latency (ms) |
|---|---|---|---|---|---|
| hashing-512 + none (lexical baseline) | 1.000 | 1.000 | 0.917 | 0.938 | <1 |
| all-MiniLM-L6-v2 + none | _todo_ | | | | |
| all-MiniLM-L6-v2 + ms-marco cross-encoder | _todo_ | | | | |

> the sample set is a smoke test. real numbers come from the large labeled set on the roadmap.

## quickstart

```bash
pip install -e ".[dev]"
rageval eval --chunk-size 50 --overlap 10                       # lexical baseline
pip install -e ".[embed]"
rageval eval --embedders hashing-512 sentence-transformers/all-MiniLM-L6-v2 \
             --rerankers none cross-encoder/ms-marco-MiniLM-L-6-v2       # full ablation
```

### as an MCP server

```bash
pip install -e ".[mcp]"
RAGEVAL_CORPUS=data/sample/corpus.jsonl python -m rageval.mcp_server
```

Tools: `search(query, k)` and `stats()`.

## how it works

```
docs -> chunk (size/overlap) -> embed -> index --top-50--> rerank -> top-k
                                                    |
                         labeled queries ---> metrics: recall@k · MRR · nDCG · p50 latency
```

| module | job |
|---|---|
| `chunking.py` | overlapping word windows, chunk ids `doc#n` |
| `embed.py` | hashing baseline (no download) + sentence-transformers |
| `index.py` | in-memory cosine search (pgvector next) |
| `rerank.py` | none / cross-encoder |
| `metrics.py` | recall@k, MRR, nDCG@k |
| `evaluate.py` | runs a config over labeled queries, reports a table row |
| `mcp_server.py` | exposes search over MCP |

## roadmap

- [ ] 200+ query labeled set on a real corpus (course notes or docs)
- [ ] pgvector backend + HNSW vs exact recall comparison
- [ ] BM25 + hybrid retrieval (reciprocal rank fusion)
- [ ] chunk size sweep chart
- [ ] answer-level evals (faithfulness) on top of retrieval evals
- [ ] HTTP transport for the MCP server

MIT licensed.
