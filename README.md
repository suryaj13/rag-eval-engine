![rag-eval-engine](assets/banner.png)

![ci](https://github.com/suryaj13/rag-eval-engine/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![mcp](https://img.shields.io/badge/MCP-server-d2a8ff)
![license](https://img.shields.io/badge/license-MIT-3fb950)

### ▶ [try it live: ask a question and see where BM25, dense and hybrid each rank the labelled answer](https://suryaj13.github.io/rag-eval-engine/)

[![search: a rank ladder shows where each retriever put the human-labelled passage](assets/search.png)](https://suryaj13.github.io/rag-eval-engine/)

**RAG you can measure.** Most RAG demos never check whether retrieval works. This one ships with the eval harness first: recall@k, MRR, nDCG, latency, and reranker ablations, plus an MCP server so Claude or Cursor can query the index directly.

## results

**Benchmark:** SQuAD v1.1 dev as passage retrieval. That's 2,067 Wikipedia passages and 1,000 sampled questions, each labeled with the passage a human wrote it about. Scoring is at the passage level, and everything runs on CPU.

![ablation](assets/ablation.png)

| retriever | recall@5 | recall@10 | MRR | nDCG@10 | p50 latency (ms) |
|---|---|---|---|---|---|
| hashed bag-of-words (512) | 0.385 | 0.439 | 0.297 | 0.324 | 0.2 |
| GloVe-100 dense, mean-pooled | 0.496 | 0.592 | 0.365 | 0.411 | 0.1 |
| **BM25** | **0.908** | **0.942** | **0.829** | **0.855** | 0.3 |
| hybrid RRF (BM25 + GloVe) | 0.750 | 0.842 | 0.615 | 0.664 | 0.5 |

<p align="center"><img src="assets/demo.gif" width="760" alt="rageval eval run"></p>

**What the numbers say:**

- **BM25 wins by a lot.** SQuAD annotators wrote their questions while looking at the passage, so the questions reuse its exact words. That's lexical overlap BM25 is built to exploit, and it's a known bias of this dataset.
- **A naive hybrid can be worse than its best part.** Equal-weight reciprocal rank fusion lets the weaker retriever pull good BM25 hits down: recall@1 drops from 0.76 to 0.50. Hybrid only helps when both retrievers are decent, or when the fusion is weighted.
- **Retrieve deep enough.** Hybrid catches up to BM25 at about k=50. That's the trade-off you buy with a reranker.

![recall at k](assets/recall_at_k.png)

**Can a better hybrid beat BM25? I tuned it honestly, and no.** I swept the fusion weight for weighted RRF and normalized-score fusion. On the test set, score fusion at 0.85 BM25 *looks* like a win (0.914 vs 0.908), but that means tuning on test data. On a disjoint 1,000-question held-out dev set, **no mix beats BM25 alone** (0.931 vs at best 0.924), so the test-set "win" is noise. RRF never gets close at any weight, because rank-only fusion throws away how confident each retriever was.

![fusion sweep](assets/fusion_sweep.png)

**And the test itself says so.** `--compare recall@5` runs a paired randomization test and a paired bootstrap over the same 1,000 questions (10,000 sign flips and resamples, seed 0):

| vs BM25 | split | recall@5 | diff | 95% CI | p | wins / losses / ties |
|---|---|---|---|---|---|---|
| score fusion, 0.85 BM25 | test | 0.914 vs 0.908 | +0.006 | [-0.001, +0.013] | 0.146 | 9 / 3 / 988 |
| score fusion, 0.85 BM25 | dev | 0.922 vs 0.931 | -0.009 | [-0.019, +0.001] | 0.103 | 8 / 17 / 975 |
| equal-weight RRF | test | 0.750 vs 0.908 | -0.158 | [-0.184, -0.133] | <0.0001 | 20 / 178 / 802 |

The "win" is 12 questions out of 1,000 that disagree, split 9 to 3; it isn't significant on test and it reverses on dev. The RRF loss is real on both splits. Two configs that rank the same passage for 98.8% of questions can't be told apart by a 0.006 gap, and the wins/losses column shows that before any p-value does.

```bash
rageval eval --corpus data/squad-dev/corpus.jsonl --queries data/squad-dev/queries.jsonl \
             --chunk-size 400 --overlap 0 --compare recall@5 \
             --retrievers bm25 "hybrid:bm25+glove-100@score=0.85" hybrid:bm25+glove-100
```

**Why BM25 wins here:** SQuAD questions reuse their passage's words. When 80%+ of a question's words appear in the gold passage, BM25 finds it **100%** of the time. Under 40% overlap that drops to **40%**. The low-overlap questions are exactly where a strong dense model should earn its keep, so a real sentence-embedding model is the next row to add.

![overlap](assets/overlap.png)

**Chunk size matters, and differently per retriever.** BM25 gets better as chunks grow (0.86 → 0.91 recall@5). Mean-pooled GloVe only improves at 25-word chunks, where the average isn't washed out.

![chunk sweep](assets/chunk_sweep.png)

**What each retriever costs.** `--cost` adds a second table: time to load the model or word vectors, time to chunk, embed and index the corpus, the memory the built index holds, and latency percentiles over the whole query set. Same 2,076 chunks (400 words) and 1,000 test questions, 50 candidates per query, one run on a 2-vCPU Xeon @ 2.1 GHz cloud container, CPU only, Python 3.13. Latency is wall clock and moves a little from run to run; memory is the Python heap the index keeps (tracemalloc), measured on a second, untimed build.

| retriever | model load (s) | index build (s) | index memory (MB) | p50 (ms) | p95 (ms) | p99 (ms) | queries/s |
|---|---|---|---|---|---|---|---|
| hashed bag-of-words (512) | 0.00 | 0.74 | 6.5 | 0.30 | 0.41 | 0.45 | 3,316 |
| GloVe-100 dense, mean-pooled | 6.53 | 0.22 | 3.3 | 0.07 | 0.11 | 0.15 | 13,762 |
| BM25 | 0.00 | 0.12 | 14.8 | 0.21 | 0.53 | 0.72 | 4,050 |
| hybrid RRF (BM25 + GloVe) | 0.00 | 0.45 | 15.6 | 0.46 | 0.88 | 1.06 | 1,976 |
| GloVe-100 HNSW (M=16, ef=40) | 0.00 | 1.52 | 3.7 | 0.41 | 0.48 | 0.55 | 2,462 |

- **BM25's index is the biggest thing here**: 14.8 MB of Python dicts and lists for its postings, against 3.3 MB for 2,076 GloVe vectors. It's also the fastest to build.
- **Loading GloVe costs more than everything else combined** (6.5 s to parse 400,000 word vectors). The vectors are now loaded once per process and shared, so the hybrid and HNSW rows above show 0.00: with `--retrievers glove-100 hybrid:bm25+glove-100 hnsw:glove-100` a full eval run went from 21.5–22.3 s to 9.5–9.9 s wall clock (three runs each, same machine), with identical results.
- **The tail is where the hybrid pays**: it runs both retrievers and fuses, so its p99 is the worst of the in-memory rows.

```bash
rageval eval --corpus data/squad-dev/corpus.jsonl --queries data/squad-dev/queries.jsonl \
             --chunk-size 400 --overlap 0 --cost \
             --retrievers hashing-512 glove-100 bm25 hybrid:bm25+glove-100 hnsw:glove-100
```

**HNSW vs exact search.** `hnsw.py` is an HNSW graph index written from scratch (the algorithm pgvector, FAISS and hnswlib use): M=16, ef_construction=64, neighbour-selection heuristic, seed 0. `scripts/bench_hnsw.py` compares it with exact cosine search on the same 2,076 SQuAD chunks (400 words) and 1,000 test questions, CPU only (2-vCPU Xeon @ 2.1 GHz cloud container, Python 3.13). "ANN recall@10" is overlap with the exact top-10; recall@5 and MRR@10 are against the human labels. Recall columns are deterministic; latency includes embedding the query.

| embedder | search | ef | ANN recall@10 | recall@5 | MRR@10 | vectors scored / query | p50 latency (ms) |
|---|---|---|---|---|---|---|---|
| GloVe-100 | exact | - | 1.000 | 0.496 | 0.355 | 2,076 | 0.05 |
| GloVe-100 | HNSW | 10 | 0.898 | 0.470 | 0.340 | 130 | 0.15 |
| GloVe-100 | HNSW | 40 | 0.992 | 0.496 | 0.355 | 289 | 0.31 – 0.32 |
| GloVe-100 | HNSW | 160 | 1.000 | 0.496 | 0.355 | 712 | 0.89 – 0.94 |
| hashed BoW-512 | exact | - | 1.000 | 0.385 | 0.288 | 2,076 | 0.25 |
| hashed BoW-512 | HNSW | 10 | 0.537 | 0.213 | 0.164 | 153 | 0.19 |
| hashed BoW-512 | HNSW | 40 | 0.773 | 0.287 | 0.219 | 344 | 0.45 |
| hashed BoW-512 | HNSW | 160 | 0.925 | 0.350 | 0.264 | 806 | 1.17 |

- **On dense vectors the approximation is nearly free.** At ef=40 GloVe keeps 99.2% of the exact top-10 and the eval result does not move (0.496 recall@5 either way), while scoring 14% of the corpus.
- **On sparse bag-of-words vectors it falls apart.** Hashed BoW vectors are mostly near-orthogonal, so the graph has few useful "closer" steps to follow: even ef=160 only reaches 0.925 and costs 3.5 points of recall@5. An ANN index should be checked against exact search for *your* embedding, not assumed lossless.
- **At 2k chunks, brute force wins on latency.** One numpy matmul over 2,076 vectors beats a Python graph walk. HNSW pays off when the corpus is large enough that scoring every vector costs more than the walk, which this benchmark does not reach; that's what the pgvector backend is for.

**The same comparison inside Postgres.** `pgvector_index.py` stores the chunks in a Postgres table with a `vector(dim)` column and an HNSW index (`vector_cosine_ops`, M=16, ef_construction=64); exact search is the same table with index scans turned off for the query, so Postgres scores every row. `scripts/bench_pgvector.py` runs the same 2,076 chunks and 1,000 test questions on Postgres 16 + pgvector 0.6.0 over local TCP, CPU only (2-vCPU Xeon @ 2.3 GHz cloud container, Python 3.13). pgvector does not take a seed for its graph, so the table gives the range over three full runs. Latency includes embedding the query and the round trip to Postgres.

| embedder | search | `hnsw.ef_search` | ANN recall@10 | recall@5 | MRR@10 | p50 latency (ms) |
|---|---|---|---|---|---|---|
| GloVe-100 | exact (seq scan) | - | 1.000 | 0.496 | 0.355 | 0.96 – 1.06 |
| GloVe-100 | HNSW | 10 | 0.950 – 0.955 | 0.481 – 0.484 | 0.342 – 0.343 | 0.39 – 0.43 |
| GloVe-100 | HNSW | 40 | 0.997 | 0.496 – 0.497 | 0.354 – 0.355 | 0.47 – 0.51 |
| GloVe-100 | HNSW | 160 | 1.000 | 0.496 | 0.355 | 0.83 – 0.87 |
| hashed BoW-512 | exact (seq scan) | - | 1.000 | 0.385 | 0.288 | 4.03 – 4.20 |
| hashed BoW-512 | HNSW | 10 | 0.687 – 0.695 | 0.254 – 0.259 | 0.189 – 0.194 | 0.56 – 0.69 |
| hashed BoW-512 | HNSW | 40 | 0.895 – 0.897 | 0.336 – 0.339 | 0.252 – 0.255 | 0.75 – 0.98 |
| hashed BoW-512 | HNSW | 160 | 0.982 | 0.371 | 0.278 | 1.13 – 1.40 |

- **Exact search in Postgres reproduces the in-memory eval exactly** (0.496 and 0.385 recall@5), which checks that storage, the `<=>` cosine operator and the score conversion are right.
- **In Postgres, HNSW is already faster at 2k chunks.** Unlike the numpy matmul above, a Postgres sequential scan computes one distance per row through the executor and then sorts, so it costs 1–4 ms; the index walk at `ef_search`=40 is 2–5x faster.
- **The dense/sparse split holds here too.** GloVe keeps 99.7% of the exact top-10 at `ef_search`=40; hashed BoW keeps about 90% and gives up ~5 points of recall@5. pgvector's graph does better than `hnsw.py` on the sparse vectors (0.895 vs 0.773 at ef=40) with the same M and ef_construction; I haven't isolated why yet.

**Answer-level evals: does the answer stay inside the retrieved context?** `answers.py` scores what a reader does with the chunks: SQuAD exact match and token F1 against the gold answers, *answer recall@k* (a gold answer string appears somewhere in the top-k chunks, the ceiling for any reader), and *faithfulness*: each answer sentence is a claim, supported when at least 80% of its content words occur in one single retrieved chunk. No LLM is involved yet, so two no-model readers check that the metric works: `best-sentence` answers with the retrieved sentence that shares the most words with the question (grounded by construction), and `random-sentence` answers with a sentence from a random passage (an ungrounded control). Same 2,076 chunks (400 words) and 1,000 test questions, k=5, seed 0, CPU only (2-vCPU Xeon @ 2.3 GHz cloud container, Python 3.13); all numbers are deterministic.

| retriever + reader | answer recall@5 | answer contains gold | EM | F1 | faithfulness | answers w/ unsupported claim |
|---|---|---|---|---|---|---|
| BM25 + best-sentence | 0.915 | 0.630 | 0.001 | 0.153 | 1.000 | 0.000 |
| BM25 + random-sentence (control) | 0.915 | 0.004 | 0.000 | 0.015 | 0.003 | 0.997 |
| hashed BoW-512 + best-sentence | 0.421 | 0.301 | 0.001 | 0.084 | 1.000 | 0.000 |
| hashed BoW-512 + random-sentence (control) | 0.421 | 0.004 | 0.000 | 0.015 | 0.006 | 0.994 |

- **The faithfulness check separates grounded from ungrounded answers** (1.000 vs 0.003), so it can be the cheap floor an LLM judge has to beat. It is lexical: it catches answers that bring in words the context never had, and misses paraphrase and flipped meaning.
- **Retrieval is no longer the bottleneck; the reader is.** BM25 puts a gold answer in the top 5 for 91.5% of questions, but the best-sentence reader's answer contains it only 63.0% of the time. With k=1 the reader gets 62.2% (answer recall@1 0.789), so four extra chunks buy it under one point.
- **EM and F1 are near zero by design here**: a whole sentence is never equal to a short span like "Dane". They become meaningful once a reader that extracts or generates a short answer is plugged in.

**Judging the judge: what does a faithfulness score miss?** The random-sentence control above is an easy test, because those answers are off-topic. `judges.py` builds harder ones with labels known by construction: an answer the passage supports, and a copy with one edit that breaks it. Any function `(answer, contexts) -> score` can be graded on the pairs. `lexical` is the check above; `bigram` is the share of the answer's word pairs found in the passage. Pairs come from the 1,000 SQuAD test questions, each judged against its labelled passage, seed 0, deterministic, CPU only (Python 3.13). "Caught" is the share of broken answers flagged, "false alarms" the share of supported answers flagged, and pair accuracy is how often the supported answer outscores its broken copy (a tie counts half, so 0.5 is a coin flip).

| judge | what was broken | pairs | caught at 0.80 | false alarms at 0.80 | caught, tuned cut | false alarms, tuned cut | pair accuracy |
|---|---|---|---|---|---|---|---|
| lexical | name/number swapped for one not in the passage | 707 | 0.075 | 0.000 | 1.000 | 0.000 | 1.000 |
| lexical | name/number swapped for another from the passage | 619 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| lexical | "not" inserted | 888 | 0.000 | 0.000 | 0.734 | 0.000 | 0.867 |
| lexical | question + wrong answer from the passage | 339 | 0.569 | 0.569 | 0.832 | 0.832 | 0.481 |
| bigram | name/number swapped for one not in the passage | 707 | 0.096 | 0.000 | 1.000 | 0.000 | 1.000 |
| bigram | name/number swapped for another from the passage | 619 | 0.040 | 0.000 | 0.963 | 0.000 | 0.981 |
| bigram | "not" inserted | 888 | 0.026 | 0.000 | 0.995 | 0.000 | 0.998 |
| bigram | question + wrong answer from the passage | 339 | 0.991 | 0.991 | 1.000 | 1.000 | 0.510 |

- **At its default 0.80 cut, the lexical check misses almost every one-fact error in a sentence.** One wrong name in a long sentence still leaves most of the words supported. The 1.000 vs 0.003 split in the previous table shows it catches off-topic answers, not wrong ones.
- **Tuning the cut doesn't fix it.** On the 1,000 held-out dev questions the best cut for both judges is 1.00, which means "flag any answer with a content word (lexical) or word pair (bigram) the passage lacks". That looks perfect on copied sentences (which can never be a false alarm here) and flags 83–100% of *correct* answers once the wording is a human's question instead of the passage's.
- **On question + answer pairs both judges are a coin flip** (0.481 and 0.510), because the wrong answer is also in the passage. Telling them apart takes reading, and that row is the one an LLM judge has to win to be worth its cost.
- The edits are mechanical, so some swaps read oddly. That makes the swap rows easier for a judge that notices bad English.

> the 8-doc set in `data/sample/` is the CI smoke test. reproduce the benchmark with `python scripts/build_squad.py && bash scripts/download_glove.sh && python scripts/make_figures.py`, the HNSW table with `python scripts/bench_hnsw.py`, the pgvector table with `RAGEVAL_PG_DSN=postgresql://... python scripts/bench_pgvector.py` (needs a Postgres with the `vector` extension), and the answer-level table with `rageval answers --corpus data/squad-dev/corpus.jsonl --queries data/squad-dev/queries.jsonl --chunk-size 400 --overlap 0 --retrievers bm25 hashing-512 --k 5`. The judge table is `rageval judges --corpus data/squad-dev/corpus.jsonl --queries data/squad-dev/queries.jsonl` (cut at 0.80), plus `--dev-queries data/squad-dev/queries_dev.jsonl` for the tuned cut.

## a second benchmark where BM25 does not win: poker heuristics

SQuAD flatters lexical search because the questions were written from the passages. The second set
here has the opposite property. It comes from
[poker-hand-reviewer](https://github.com/suryaj13/poker-hand-reviewer): the corpus is its 32
heuristic cards, each query is a plain-language description of a river spot, and the labels say
which cards are about that spot. The labels are not hand-written; they come from a structured test
per card over the facts of the spot. A spot description and the rule that applies to it share few
words ("checks the turn then bets the river" vs "a river bet after a checked turn has more bluffs").

| retriever | recall@5 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| hashed bag-of-words (512) | 0.141 | 0.281 | 0.297 | 0.207 |
| BM25 | 0.231 | 0.431 | 0.524 | 0.351 |
| BM25 + RM3 query expansion (defaults) | 0.157 | 0.314 | 0.330 | 0.232 |

200 queries, 32 cards, 5.8 relevant cards per query on average. BM25 goes from 0.908 recall@5 on
SQuAD to 0.231 here. That gap is why the reviewer matches on structure first and uses text search
only to order what is left, and it is the set a sentence-embedding model or a reranker has to prove
itself on next.

```bash
rageval eval --corpus data/poker-heuristics/corpus.jsonl --queries data/poker-heuristics/queries.jsonl \
             --chunk-size 400 --overlap 0 --retrievers hashing-512 bm25 bm25-rm3
```

**Does classic query expansion fix the vocabulary gap? No.** `bm25-rm3` is BM25 with RM3
pseudo-relevance feedback (`RM3Index`): search once, treat the top 10 hits as relevant, build a
relevance model from their words weighted by first-pass score, keep its 10 most likely words,
mix them 50/50 with the query and search again (Anserini's defaults). It's the standard no-model
answer to "the query and the passage use different words". Paired tests against BM25 (recall@5,
10,000 sign flips and resamples, seed 0):

| set | config | recall@5 | diff | 95% CI | p | wins / losses / ties |
|---|---|---|---|---|---|---|
| poker heuristics | RM3, defaults | 0.157 vs 0.231 | -0.074 | [-0.097, -0.052] | <0.0001 | 24 / 92 / 84 |
| SQuAD test | RM3, defaults | 0.873 vs 0.908 | -0.035 | [-0.050, -0.020] | <0.0001 | 14 / 49 / 937 |
| SQuAD dev | RM3, defaults | 0.883 vs 0.931 | -0.048 | [-0.063, -0.033] | <0.0001 | 7 / 55 / 938 |
| SQuAD dev | RM3, best of 36 (fb=1, terms=5, orig=0.9) | 0.932 vs 0.931 | +0.001 | [-0.005, +0.008] | 1.0000 | 6 / 5 / 989 |
| SQuAD test | same config | 0.907 vs 0.908 | -0.001 | [-0.007, +0.005] | 1.0000 | 5 / 6 / 989 |
| poker heuristics | same config | 0.218 vs 0.231 | -0.013 | [-0.028, +0.001] | 0.0824 | 20 / 33 / 147 |

At the defaults it loses significantly everywhere. Tuned on SQuAD dev (feedback docs 1/3/5/10 x
terms 5/10/20 x query weight 0.5/0.7/0.9), the best setting is the one that expands least, and it
ties BM25 on dev and test: the tuning's answer is "turn it off". On the poker set the reason is
visible in the expansion. For a "facing a medium bet with a bluff-catcher vs a tight-passive
player" query, the words RM3 adds are *bluff, bet, hands, your, not, bluffs, player, range*:
words nearly every one of the 32 cards uses, so they push every card up together and blur the
query instead of sharpening it. On SQuAD there is one relevant passage per question and BM25
already finds it 91% of the time, so feedback from the top 10 mostly adds the other nine
passages' words. RM3 is built for recall-oriented search over large collections with many
relevant documents; neither set is that. It also costs about 6x BM25's latency at the defaults
(1.4 vs 0.2 ms p50 on SQuAD test, 2-core cloud CPU). So the vocabulary gap still needs a real
embedding model or a reranker, which is the row the MiniLM download will add.

**Which queries does each retriever miss? Slice by overlap.** `--slice-by overlap` scores each
query by the share of its distinct content words (BM25's tokenizer, stopwords dropped) that appear
in its relevant cards, cuts the set into terciles of that score (ties stay in one slice), and
breaks a metric down per slice, paired across configs. `--per-query FILE` writes one jsonl row per
query with every config's scores, the rank of its first relevant card, and its overlap and slice:
the file to open when asking why a config lost.

```bash
rageval eval --corpus data/poker-heuristics/corpus.jsonl --queries data/poker-heuristics/queries.jsonl \
             --chunk-size 400 --overlap 0 --retrievers bm25 hashing-512 hybrid:bm25+hashing-512 \
             --slice-by overlap --per-query misses.jsonl
```

| config (recall@10) | low overlap (n=70, 0.21-0.45) | mid overlap (n=64, 0.45-0.56) | high overlap (n=66, 0.56-0.77) |
|---|---|---|---|
| BM25 | 0.401 | 0.429 | 0.466 |
| hashed bag-of-words (512) | 0.253 | 0.287 | 0.305 |
| hybrid (RRF) | 0.298 | 0.322 | 0.330 |

On this set overlap moves every retriever by about the same amount and never changes the order:
even the top third of queries shares at most 77% of its words with the right cards, so no slice
looks like SQuAD. The breakdown is there for the row that should change the order, a sentence
embedder, whose gain over BM25 should be largest in the low-overlap column.

## quickstart

```bash
pip install -e ".[dev]"
rageval eval --chunk-size 50 --overlap 10                       # smoke test
python scripts/build_squad.py && bash scripts/download_glove.sh
rageval eval --corpus data/squad-dev/corpus.jsonl --queries data/squad-dev/queries.jsonl \
             --chunk-size 400 --overlap 0 \
             --retrievers hashing-512 glove-100 bm25 hybrid:bm25+glove-100   # SQuAD benchmark
pip install -e ".[embed]"
rageval eval --embedders hashing-512 sentence-transformers/all-MiniLM-L6-v2 \
             --rerankers none cross-encoder/ms-marco-MiniLM-L-6-v2       # full ablation
rageval eval --retrievers bm25 --rerankers cross-encoder/ms-marco-MiniLM-L-6-v2 \
             --candidates 50 --rerank-depth 5 10 20 50                   # reranker depth sweep
```

`--compare METRIC` (recall@5, recall@10, mrr or ndcg@10) adds a second table testing every config against the first one on the same queries: a paired randomization p-value (exact when 16 or fewer queries differ), a 95% paired-bootstrap interval for the difference, and per-query wins / losses / ties. `hybrid:<a>+<b>@rrf=0.7` or `@score=0.85` weights the fusion toward `<a>`.

A cross-encoder costs one forward pass per (query, passage) pair, so `--rerank-depth N` rescores only the top N of the `--candidates` retrieved hits; the rest keep the retriever's order below them. Each reranked row also prints the pairs it scored per query to stderr, which is the number its cost scales with. Model names can be local directories too.

### on a BEIR dataset

```bash
# any folder with corpus.jsonl, queries.jsonl and qrels/<split>.tsv
rageval eval --beir path/to/scifact --split test --retrievers bm25 hashing-512
```

`beir.py` follows the BEIR conventions that change scores: titles are prepended to the text, nDCG uses graded labels with linear gain, and a document with the same id as the query never counts as a hit. Relevant documents missing from the corpus stay in the denominator and print a warning. `tests/test_beir.py` checks recall, MRR and nDCG against `pytrec_eval` (the scorer BEIR uses) on 200 random graded rankings. `build_squad.py` also writes SQuAD in this layout, and `--beir data/squad-dev/beir` gives the same recall, MRR and nDCG as the results table above. MRR here looks at the top 50 chunks, not the top 10.

### with an LLM as the faithfulness judge

```bash
export RAGEVAL_LLM_API_KEY=...   # not needed for a local Ollama or vLLM server
rageval judges --corpus data/squad-dev/corpus.jsonl --queries data/squad-dev/queries.jsonl \
               --judges lexical bigram llm --max-pairs 50 \
               --llm-base-url https://your-endpoint/v1 --llm-model your-model \
               --llm-cache judge-cache.jsonl --llm-price 0.10 0.40   # USD per million tokens in, out
```

`llm_judge.py` works with any OpenAI-compatible endpoint and is graded on the same labelled pairs as the lexical judges, with calls, tokens, p50 latency and cost printed next to the table. A reply without a valid score is retried once and then its pair is left out with a warning; scoring it 0 would credit the judge with an error it never caught. Replies are cached, so an interrupted run resumes without paying twice. All 2,553 pairs take two calls each, which is why `--max-pairs` exists. It is tested against a fake HTTP endpoint; no real model has been scored yet, so there is no LLM row in the results.

### with an LLM as the reader

```bash
export RAGEVAL_LLM_API_KEY=...   # not needed for a local Ollama or vLLM server
rageval answers --corpus data/squad-dev/corpus.jsonl --queries data/squad-dev/queries.jsonl \
                --chunk-size 400 --overlap 0 --retrievers bm25 --k 5 \
                --readers best-sentence llm --max-queries 200 \
                --llm-base-url https://your-endpoint/v1 --llm-model your-model \
                --llm-cache reader-cache.jsonl --llm-price 0.10 0.40
```

`llm_reader.py` answers from the numbered top-k chunks and is scored by the same EM / F1 / faithfulness columns as the baseline readers, so its row lands in the same table. It is asked for the shortest span, because EM and F1 punish a right answer wrapped in a sentence, and it may abstain with `null` when the chunks don't contain the answer. An abstention scores 0 on correctness and asserts nothing, so it is faithful by definition; the abstention rate is printed next to the row, because a reader that never answers would otherwise get a perfect faithfulness score. A reply that never parses (after one retry) counts as a wrong answer and is left out of the faithfulness average instead of counting as faithful. It shares `llm.py` with the judge: the same retries, reply cache and cost line. It is tested against a fake endpoint, including an oracle model whose EM must equal answer recall@k; no real model has been run, so there is no LLM row in the results.

### as a regression gate in CI

```bash
rageval eval --corpus data/poker-heuristics/corpus.jsonl --queries data/poker-heuristics/queries.jsonl \
             --chunk-size 400 --overlap 0 --retrievers bm25 bm25-rm3 hashing-512 hybrid:bm25+hashing-512 \
             --save benchmarks/poker-heuristics.json        # once, and whenever a change is meant to move the numbers
rageval eval ...same flags... --baseline benchmarks/poker-heuristics.json   # in CI: exit 1 on a regression
```

`--save` writes every config's means and its per-query scores, with a fingerprint of the corpus, the queries (in order), chunking and `--candidates`. `--baseline` reruns, pairs each config with the saved one query by query, and fails when a gated metric (`--gate-metrics`, default recall@10 and nDCG@10) dropped by more than `--max-drop` (0.01) **and** the paired randomization test gives p below `--alpha` (0.05). Both conditions, so that three queries flipping on a small set don't block a merge, and neither does a significant but negligible 0.001. A config in the baseline that is missing from the run fails too, and a baseline whose fingerprint differs is refused instead of compared, because per-query pairing means nothing on different queries. Latency is saved but never gated; it depends on the machine. This repo's own CI runs the gate on the poker-heuristics benchmark against `benchmarks/poker-heuristics.json`.

What it catches, on that benchmark (one run each, seed 0, 10,000 sign flips): setting BM25's length normalisation `b` to 2.0 instead of 0.75 fails 4 of 8 checks, e.g. BM25 recall@10 0.431 → 0.399 (p < 0.0001, 4 wins / 33 losses) and the BM25+hashing hybrid's nDCG@10 0.261 → 0.240. Two other edits I tried pass, and the gate is right to pass them: `b = 0` and dropping stopword removal both *raise* BM25's nDCG@10 or recall@10 significantly on these short cards and are reported as `improved`, which is a lead for tuning, not a failure.

### as an MCP server

```bash
pip install -e ".[mcp]"
# stdio: your MCP client launches the process
RAGEVAL_CORPUS=data/sample/corpus.jsonl python -m rageval.mcp_server
# Streamable HTTP: one long-lived server at http://127.0.0.1:8000/mcp, many clients
python -m rageval.mcp_server --transport http --port 8000 --retriever bm25
```

Tools: `search(query, k)` (k from 1 to 50) and `stats()`. Over HTTP there is also a plain `GET /healthz`. `--retriever` takes anything the eval harness does (`bm25`, an embedder name, `hybrid:<a>+<b>`). The server has no auth, so it binds loopback only and refuses `--host 0.0.0.0` unless you pass `--allow-remote`. `--stateless` drops per-client sessions so it can sit behind a load balancer.

**What the protocol costs.** `scripts/bench_mcp.py` times the same BM25 `search` (k=5, 5 short queries cycled, 500 calls after 20 warmup) three ways on the SQuAD corpus (2,076 chunks at 400 words). Three runs on a 2-vCPU Xeon @ 2.3 GHz cloud container, CPU only, Python 3.13:

| path | p50 latency (ms) |
|---|---|
| `index.search()` directly | 0.02 |
| MCP client, in-process (JSON-RPC, no network) | 0.43 – 0.46 |
| MCP client over Streamable HTTP, loopback, one session | 2.7 – 3.4 |

So on this corpus the retrieval itself is a rounding error: the protocol and the HTTP hop are ~99% of a tool call. That's fine next to an LLM turn, but it's why you reuse one session instead of reconnecting per call.

## how it works

```mermaid
flowchart LR
    D[docs] --> C[chunk<br/>size / overlap]
    C --> B[BM25<br/>inverted index]
    C --> E[embed<br/>hashing · GloVe · MiniLM] --> V[(vector index)]
    B --> F{RRF fusion}
    V --> F
    F --> R[rerank<br/>none · cross-encoder] --> K[top-k]
    Q[labeled queries] --> M[metrics<br/>recall@k · MRR · nDCG · p50]
    K --> M
    K --> MCP[MCP server<br/>search · stats]
```

| module | job |
|---|---|
| `chunking.py` | overlapping word windows, chunk ids `doc#n` |
| `embed.py` | hashing baseline (no download), GloVe mean-pooling, sentence-transformers |
| `bm25.py` | Okapi BM25 inverted index + hybrid reciprocal rank fusion |
| `index.py` | in-memory exact cosine search |
| `hnsw.py` | HNSW approximate search from scratch (`--retrievers hnsw:glove-100`) |
| `pgvector_index.py` | Postgres + pgvector storage, exact or HNSW (`--retrievers pgvector:glove-100`, `pgvector-exact:glove-100`; needs `RAGEVAL_PG_DSN`) |
| `beir.py` | loads any dataset in the BEIR folder layout (`rageval eval --beir DIR`) |
| `rerank.py` | none / cross-encoder |
| `metrics.py` | recall@k, MRR, nDCG@k |
| `stats.py` | paired significance between two configs: randomization test p-value, bootstrap CI (`rageval eval --compare`) |
| `regress.py` | the regression gate: saved runs with a data fingerprint, paired checks against a baseline (`rageval eval --save` / `--baseline`) |
| `answers.py` | answer-level evals: EM / F1, answer recall@k, lexical faithfulness, baseline readers (`rageval answers`) |
| `judges.py` | grades the faithfulness judges on supported vs minimally broken answers (`rageval judges`) |
| `llm.py` | OpenAI-compatible chat client shared by the LLM judge and reader: retries with backoff, a JSONL reply cache, token and cost counts |
| `llm_judge.py` | LLM faithfulness judge (`rageval judges --judges llm`) |
| `llm_reader.py` | LLM reader that answers from the retrieved chunks or abstains (`rageval answers --readers llm`) |
| `evaluate.py` | runs a config over labeled queries, reports a table row; `--cost` adds build time, index memory and latency percentiles |
| `mcp_server.py` | exposes search over MCP, stdio or Streamable HTTP |
| `web/` | the [live site](https://suryaj13.github.io/rag-eval-engine/): `web/src/engine/` is a JS port that runs the benchmark in your browser, parity-tested against the Python; the React app around it is built to `docs/` |

## the demo site

```bash
cd web
npm install
npm run dev      # local dev server
npm run build    # writes the static site to ../docs, which GitHub Pages serves
```

Three views: **Search** (one question, three ranked lists, and a rank ladder showing where each retriever put the labelled answer), **Benchmark** (the published numbers, re-runnable on all 1,000 questions in the tab, with the fusion sweep and lexical-overlap charts drawn from `assets/results.json`) and **Your docs** (chunk and search pasted text locally). The built site in `docs/` is committed, so rebuild before pushing a change to `web/`. UI components are vendored as source under `web/src`: [BoardUI](https://www.boardui.com) (controls and design tokens, MIT), [React Bits](https://reactbits.dev) (count-up) and [affectUI](https://www.affectui.com) (number ticker, MIT). Their licence files sit next to the code. Type is IBM Plex and Source Serif 4 (OFL).

## roadmap

- [x] 1,000-query labeled benchmark on a real corpus (SQuAD v1.1 dev)
- [x] BM25 + hybrid retrieval (reciprocal rank fusion)
- [x] chunk size sweep chart
- [ ] MiniLM + cross-encoder rows (needs a Hugging Face download)
  - done: rerank depth (`--rerank-depth`, `--candidates`) with a per-query count of reranker pairs, and the sentence-transformers embedder and cross-encoder tested offline on tiny randomly initialised models built in the test. Left: download the real MiniLM weights and publish the rows
- [x] weighted RRF + normalized-score fusion, tuned on a held-out dev set
- [ ] a harder benchmark with less lexical overlap (Natural Questions or BEIR)
  - done: a BEIR-format loader with graded nDCG, checked against `pytrec_eval` and on SQuAD. Next: download a real BEIR set (SciFact, NQ) and publish its numbers
- [x] pgvector backend + HNSW vs exact recall comparison (`hnsw.py` from scratch, then `pgvector_index.py` in Postgres)
- [ ] answer-level evals (faithfulness) on top of retrieval evals
  - done: `rageval answers` with EM/F1, answer recall@k and a lexical faithfulness check, validated with a grounded and an ungrounded no-model reader on SQuAD
  - done: `rageval judges`, a labelled set of supported vs minimally broken answers that grades any faithfulness judge
  - done: an LLM judge (`rageval judges --judges llm`) with retries, a reply cache and cost tracking, tested against a fake endpoint
  - done: an LLM reader (`rageval answers --readers llm`) that answers with a span or abstains, sharing the judge's client; abstention rate reported, unparseable replies scored wrong and kept out of faithfulness; tested against a fake endpoint. Next: publish a real model's reader and judge rows
- [x] HTTP transport for the MCP server (Streamable HTTP, with a latency comparison)
- [x] paired significance tests for config comparisons (`--compare`: randomization p-value, bootstrap CI, wins/losses/ties)
- [x] cost per config (`--cost`): model load, index build time and memory, p50/p95/p99 latency, queries/s
- [x] retrieval regression gate (`--save` / `--baseline`): fails CI only on significant drops, run on every push
- [x] RM3 query expansion (`bm25-rm3`), tested against paired significance on both benchmarks (it loses; tuned on dev, it ties)
- [x] metrics sliced by query-vs-answer lexical overlap (`--slice-by overlap`) and a per-query dump for error analysis (`--per-query`)

MIT licensed.
